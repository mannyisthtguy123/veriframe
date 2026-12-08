"""Opening-specific locked manga page. Only an interior coat patch may change.
This mask is calibrated to the approved 1280x720 Caleb opening, not other shots.
"""
import argparse
import asyncio
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

VERSION=1

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)

def coat_mask(size):
    if size!=(1280,720):
        raise ValueError('Opening mask requires the approved 1280x720 frame')
    # Inside the right torso of the brown coat: excludes head, arms and silhouette.
    hard=Image.new('L',size,0)
    ImageDraw.Draw(hard).ellipse((940,360,1020,490),fill=255)
    soft=hard.filter(ImageFilter.GaussianBlur(8))
    # Clip the blur back to the hard region so protected pixels stay exact.
    return Image.fromarray(np.where(np.asarray(hard)>0,np.asarray(soft),0).astype('uint8'))

def composite_locked(base,generated,mask,output):
    if generated.size!=base.size:
        raise ValueError('Repair changed image dimensions; refusing composite')
    result=Image.composite(generated.convert('RGB'),base.convert('RGB'),mask)
    protected=np.asarray(mask)==0
    if not np.array_equal(np.asarray(result)[protected],np.asarray(base.convert('RGB'))[protected]):
        raise ValueError('Protected pixels changed')
    tmp=output.with_suffix('.partial.png')
    result.save(tmp)
    tmp.replace(output)

def assemble(paths,out):
    w,h,g=640,360,8
    page=Image.new('RGB',(2*w+3*g,3*h+4*g),'white')
    boxes=[]
    for i,p in enumerate(paths):
        with Image.open(p) as im:
            panel=im.convert('RGB').resize((w,h),Image.Resampling.LANCZOS)
        x,y=g+(i%2)*(w+g),g+(i//2)*(h+g)
        page.paste(panel,(x,y)); boxes.append([x,y,x+w,y+h])
    tmp=out.with_suffix('.partial.png'); page.save(tmp); tmp.replace(out)
    return boxes

async def run(args):
    from veriframe.config import load_config
    from veriframe.backends.comfy import ComfyWorkerPool
    ep=Path('workspace/shows/hex_west/ep01')
    anchor=Path(args.anchor)
    with Image.open(anchor) as im: base=im.convert('RGB')
    mask=coat_mask(base.size)
    cfg=load_config('configs/runpod.yaml')
    workflow=Path('workflows/inpaint_recovery.json')
    key=hashlib.sha256(json.dumps({'version':VERSION,'anchor':digest(anchor),
        'workflow':digest(workflow),'code':digest(__file__),'cfg':cfg.model_dump()},sort_keys=True).encode()).hexdigest()[:16]
    out=ep/'manga_pages_locked'/key; out.mkdir(parents=True,exist_ok=True)
    mask_path=out/'coat_mask.png'; mask.save(mask_path)
    overlay=base.copy(); tint=Image.new('RGB',base.size,(255,60,60))
    Image.composite(tint,base,mask.point(lambda v:int(v*.6))).save(out/'mask_preview.png')
    pool=ComfyWorkerPool(cfg,worker_urls=['http://127.0.0.1:8188','http://127.0.0.1:8189'])
    paths=[]
    for i in range(6):
        path=out/f'panel_{i+1:02d}.png'; record=path.with_suffix('.json')
        cached=path.exists() and record.exists() and json.loads(record.read_text()).get('sha256')==digest(path)
        if not cached:
            if i in (0,5):
                base.save(path)
                print(f'Panel {i+1}/6: exact base frame',flush=True)
            else:
                print(f'Panel {i+1}/6: coat-interior variation only',flush=True)
                raw=out/f'repair_{i}'
                prompt=('anime screencap, brown canvas coat fabric, restrained cel shading, '
                        'same brown color and blue night lighting, very slight cloth tension '
                        'from quiet breathing, simple smooth folds, no new objects, no patterns')
                generated=await pool.inpaint_region(anchor,mask_path,prompt,.35,i,raw)
                with Image.open(generated) as im:
                    composite_locked(base,im,mask,path)
            save_json(record,{'sha256':digest(path),'protected_pixels':'exact base image'})
        else:
            print(f'Panel {i+1}/6: reusing verified panel',flush=True)
        with Image.open(path) as im:
            protected=np.asarray(mask)==0
            if not np.array_equal(np.asarray(im.convert('RGB'))[protected],np.asarray(base)[protected]):
                raise ValueError(f'Protected-area mismatch: {path}')
        paths.append(path)
    page=out/'manga_page.png'; boxes=assemble(paths,page)
    save_json(out/'manifest.json',{
        'status':'needs_visual_review','shot_id':'ep01_sc01_sh01','page':str(page),
        'page_sha256':digest(page),'duration_seconds':5,'audio_mode':'internal_narration',
        'reading_order':'left-to-right, top-to-bottom','anchor':str(anchor),
        'anchor_sha256':digest(anchor),'mask':str(mask_path),
        'panels':[{'path':str(p),'sha256':digest(p),'box':b,'time_seconds':i,
                   'direction':'Still pose, closed mouth, minor interior coat variation only'}
                  for i,(p,b) in enumerate(zip(paths,boxes))],
        'video_ready':False,
        'limitations':'No blink or head/limb movement; background and face exactly fixed in panels. Video model can still introduce motion or drift between guides.'
    })
    if args.remove_old_run:
        old=ep/'manga_pages/2dcab72e9af08044'
        if old.is_symlink(): raise ValueError('Refusing cleanup of symlink')
        if old.exists():
            if anchor.resolve().is_relative_to(old.resolve()):
                raise ValueError('Refusing to remove the anchor')
            shutil.rmtree(old)
            print('Deleted old active manga run:',old,flush=True)
        else: print('Old active manga run already removed.',flush=True)
    print('COMPLETE:',page,flush=True)
    print('OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/'+page.relative_to('workspace').as_posix(),flush=True)
    print('Panel geometry verified. No video generated or automatically approved.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anchor',default='workspace/shows/hex_west/ep01/pilot_assets/caleb_manga_anchor.png')
    p.add_argument('--remove-old-run',action='store_true')
    args=p.parse_args()
    from veriframe.jobs import production_lease
    with production_lease(): asyncio.run(run(args))
