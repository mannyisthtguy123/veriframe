"""One fresh six-panel page request. No img2img, inpainting, or automatic video."""
import asyncio
import json
import shutil
from datetime import datetime
from pathlib import Path
from PIL import Image
from veriframe.config import load_config
from veriframe.backends.comfy import ComfyWorkerPool, _inject_placeholders
from veriframe.jobs import production_lease

PROMPT = (
    'colored manga storyboard page, exactly six panels, regular two columns and '
    'three rows, equal rectangular panels, thin white gutters, left to right reading order. '
    'Every panel depicts the SAME teenage boy in the SAME fixed full-body side view: '
    'short messy black hair, amber eyes, brown long canvas coat, beige shirt, '
    'dark trousers, brown boots. Seated on the right facing left, arms folded on '
    'bent knees, lips closed. Wet horizontal wooden floorboards, timber post at '
    'far right, overhead shelter, blue night rain behind him. '
    'Identical camera, body proportions, costume, boots, floorboards and shelter '
    'in all panels. One continuous quiet moment, tiny changes only. '
    'Panel one resting. Panel two slight inhale. Panel three slight exhale. '
    'Panel four eyes glance upward. Panel five blink. Panel six eyes open at rest. '
    'Mouth closed throughout. Consistent clean anime linework, restrained cel shading, '
    'brown and cool blue palette, one boy per panel, no lettering.'
)
NEGATIVE = (
    'open mouth, teeth, speaking, speech bubbles, captions, text, numbers, '
    'extra people within a panel, different costumes, different viewpoints, '
    'closeup, face crop, pale oval, patch, photorealistic texture, '
    'deformed limbs, extra legs, extra fingers, irregular panel layout'
)

async def main():
    ep=Path('workspace/shows/hex_west/ep01')
    cfg=load_config('configs/runpod.yaml')
    workflow=json.loads(Path('workflows/keyframe.json').read_text())
    if workflow.get('5',{}).get('class_type')!='EmptyLatentImage':
        raise SystemExit('Unexpected image workflow; nothing deleted or rendered.')
    graph=_inject_placeholders(workflow,{
        '__MODEL__':cfg.models.image_gen,'__PROMPT__':PROMPT,
        '__NEGATIVE_PROMPT__':NEGATIVE,'__WIDTH__':1280,'__HEIGHT__':1088,
        '__SEED__':int(datetime.now().timestamp()) % (2**31-1),
    })
    if '__' in json.dumps(graph):
        raise SystemExit('Unresolved workflow placeholders; nothing deleted.')
    # Clear only the two failed storyboard experiments, not reference assets.
    targets=[ep/'manga_pages/2dcab72e9af08044',ep/'manga_pages_locked']
    if any(p.is_symlink() for p in targets):
        raise SystemExit('Unexpected symlink; nothing deleted.')
    for path in targets:
        if path.exists():
            shutil.rmtree(path)
            print('Deleted failed storyboard output:',path,flush=True)
    out=ep/'manga_pages_fresh'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    (out/'workflow.json').write_text(json.dumps(graph,indent=2))
    (out/'request.json').write_text(json.dumps({
        'prompt':PROMPT,'negative_prompt':NEGATIVE,'model':cfg.models.image_gen,
        'status':'unreviewed','reference_conditioning':False,
        'note':'Single page generation; exact panel count and identity need visual review.'
    },indent=2))
    pool=ComfyWorkerPool(cfg,worker_urls=['http://127.0.0.1:8188'])
    partial=out/'manga_page.partial.png'
    print('Rendering ONE fresh page from noise. No patches or old panels used.',flush=True)
    await pool._run_graph(graph,partial)
    with Image.open(partial) as im: im.verify()
    page=out/'manga_page.png'; partial.replace(page)
    print('COMPLETE:',page,flush=True)
    print('OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/'+page.relative_to('workspace').as_posix(),flush=True)
    print('Needs visual review: six panels, consistent identity, closed mouths. No video started.',flush=True)

if __name__=='__main__':
    with production_lease(): asyncio.run(main())
