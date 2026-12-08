"""Generate six temporal panels of ONE shot and assemble one reviewable manga PNG.
Does not animate, approve frames, synthesize speech, or mutate the episode plan.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from PIL import Image

VERSION = 1

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def compose(paths, output, size=(640, 360), gutter=8):
    if len(paths) != 6:
        raise ValueError('Exactly six panels are required')
    w, h = size
    page = Image.new('RGB', (2*w+3*gutter, 3*h+4*gutter), 'white')
    boxes = []
    for i, path in enumerate(paths):
        with Image.open(path) as src:
            if abs(src.width / src.height - 16/9) > .03:
                raise ValueError(f'Panel must be 16:9: {path}')
            panel = src.convert('RGB').resize(size, Image.Resampling.LANCZOS)
        x, y = gutter+(i%2)*(w+gutter), gutter+(i//2)*(h+gutter)
        page.paste(panel, (x,y))
        boxes.append([x,y,x+w,y+h])
    tmp = output.with_suffix('.partial.png')
    page.save(tmp)
    tmp.replace(output)
    return boxes

async def build(cfg, pool, shot, bible, anchor, out_root, beats, duration, silent, progress=print):
    if len(beats) != 6 or not all(isinstance(b,str) and b.strip() for b in beats):
        raise ValueError('Provide six nonempty ordered panel directions')
    # Anchor each panel to the same image, not the last result, to limit drift.
    spec = {'version':VERSION,'shot':shot.model_dump(),'bible':bible.model_dump(),
            'config':cfg.model_dump(),'anchor':digest(anchor), 'beats':beats,
            'duration':duration,'silent':silent,
            'workflow':digest(Path('workflows/keyframe_continuity.json')),
            'generator':digest(Path(__file__))}
    key = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    out = out_root / key
    out.mkdir(parents=True,exist_ok=True)
    save_json(out/'request.json',spec)
    cast = '; '.join(c.visual_description for c in bible.characters
                    if c.character_id in shot.characters_present)
    paths = []
    for i, beat in enumerate(beats):
        path = out/f'panel_{i+1:02d}.png'
        receipt = out/f'panel_{i+1:02d}.json'
        reused = False
        if path.exists() and receipt.exists():
            reused = json.loads(receipt.read_text()).get('sha256') == digest(path)
        if not reused:
            panel = shot.model_copy(deep=True)
            panel.visual_prompt = (
                shot.visual_prompt + '. ' + cast + '. ' + bible.style_prompt
                + '. Same fixed camera, same character identity, costume, setting and lighting '
                'as reference. One borderless 16:9 frame, one moment of this same shot. '
                + beat + ('. Lips gently together, closed mouth, silent expression.' if silent else '')
            )
            panel.negative_prompt = shot.negative_prompt + ', collage, panels, grid, text, speech bubbles, extra people'
            if silent:
                panel.negative_prompt += ', open mouth, talking, teeth, moving jaw'
            progress(f'Panel {i+1}/6: generating', flush=True)
            tmp = out/f'panel_{i+1:02d}.partial.png'
            await pool.render_conditioned_keyframe(panel,anchor,tmp,denoise=.35,seed=73000+i)
            with Image.open(tmp) as im:
                im.verify()
            tmp.replace(path)
            save_json(receipt,{'sha256':digest(path),'direction':beat,'prompt':panel.visual_prompt})
        else:
            progress(f'Panel {i+1}/6: reusing saved panel', flush=True)
        paths.append(path)
    page = out/'manga_page.png'
    boxes = compose(paths,page)
    save_json(out/'manifest.json',{
        'status':'needs_visual_review','shot_id':shot.shot_id,'page':str(page),
        'page_sha256':digest(page),'reading_order':'left-to-right, top-to-bottom',
        'duration_seconds':duration,'audio_mode':'internal_narration' if silent else 'unspecified',
        'panels':[{'path':str(p),'sha256':digest(p),'box':box,
                   'time_seconds':round(i*duration/5,3),'direction':beats[i]}
                  for i,(p,box) in enumerate(zip(paths,boxes))],
        'video_ready':False,
        'note':'Review identity, mouth closure, anatomy and continuity. Requires a separate timed-keyframe video workflow; do not feed this grid to single-image animation.'
    })
    return page

async def main(args):
    from veriframe.config import load_config
    from veriframe.schema import ShotList, ShowBible
    from veriframe.backends.comfy import ComfyWorkerPool
    ep = Path(args.episode)
    shot = ShotList.model_validate_json((ep/'shot_list.json').read_text()).shots[args.shot-1]
    bible = ShowBible.model_validate_json((ep.parent/'show_bible.json').read_text())
    beats = json.loads(Path(args.beats).read_text())
    cfg = load_config('configs/runpod.yaml')
    cfg.render.width, cfg.render.height = 1280,720
    pool = ComfyWorkerPool(cfg,worker_urls=['http://127.0.0.1:8188','http://127.0.0.1:8189'])
    page = await build(cfg,pool,shot,bible,Path(args.anchor),ep/'manga_pages',beats,args.duration,args.silent)
    print('COMPLETE:',page,flush=True)
    print('MEDIA PATH: /media/'+page.relative_to('workspace').as_posix(),flush=True)
    print('Review page before animation. No video generated.',flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode',default='workspace/shows/hex_west/ep01')
    parser.add_argument('--shot',type=int,default=1)
    parser.add_argument('--anchor',required=True)
    parser.add_argument('--beats',required=True,help='JSON array of exactly six temporal directions')
    parser.add_argument('--duration',type=float,default=5)
    parser.add_argument('--silent',action='store_true',help='Closed mouth in every panel; internal narration')
    args=parser.parse_args()
    if args.shot < 1 or not 0 < args.duration <= 12:
        parser.error('Shot must be positive and duration must be in (0,12]')
    from veriframe.jobs import production_lease
    with production_lease():
        asyncio.run(main(args))
