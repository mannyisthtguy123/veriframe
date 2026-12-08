"""Reference-conditioned Qwen opening storyboard test; no episode state changes."""
import argparse
import asyncio
import hashlib
import json
from datetime import datetime
from pathlib import Path
import urllib.request
from PIL import Image


def make_graph(prompt,second_reference=False):
    def node(kind,**inputs): return {'class_type':kind,'inputs':inputs}
    g={
      '1':node('UNETLoader',unet_name='qwen_image_edit_2509_fp8_e4m3fn.safetensors',weight_dtype='default'),
      '2':node('CLIPLoader',clip_name='qwen_2.5_vl_7b_fp8_scaled.safetensors',type='qwen_image'),
      '3':node('VAELoader',vae_name='qwen_image_vae.safetensors'),
      '4':node('LoadImage',image='__SCENE_REF__'),
      '5':node('TextEncodeQwenImageEditPlus',clip=['2',0],vae=['3',0],image1=['4',0],prompt=prompt),
      '6':node('TextEncodeQwenImageEditPlus',clip=['2',0],vae=['3',0],image1=['4',0],prompt=''),
      '7':node('EmptySD3LatentImage',width=1280,height=1088,batch_size=1),
      '8':node('ModelSamplingAuraFlow',model=['1',0],shift=3.0),
      '9':node('CFGNorm',model=['8',0],strength=1.0),
      '10':node('KSampler',model=['9',0],seed=837211,steps=20,cfg=4.0,
                sampler_name='euler',scheduler='simple',positive=['5',0],negative=['6',0],latent_image=['7',0],denoise=1.0),
      '11':node('VAEDecode',samples=['10',0],vae=['3',0]),
      '12':node('SaveImage',images=['11',0],filename_prefix='veriframe_qwen_storyboard'),
    }
    if second_reference:
        g['13']=node('LoadImage',image='__CHARACTER_REF__')
        for key in ('5','6'): g[key]['inputs']['image2']=['13',0]
    return g

async def main(args):
    from veriframe.config import load_config
    from veriframe.backends.comfy import ComfyWorkerPool
    ep=Path('workspace/shows/hex_west/ep01')
    shot=json.loads((ep/'shot_list.json').read_text())['shots'][0]
    if shot['shot_id']!='ep01_sc01_sh01' or shot['characters_present']!=['caleb']:
        raise SystemExit('This test is restricted to the Caleb-only opening.')
    script=json.loads((ep/'episode_script.json').read_text())
    scene=next(s for s in script['scenes'] if s['scene_id']==shot['scene_id'])
    bible=json.loads((ep.parent/'show_bible.json').read_text())
    char=next(c for c in bible['characters'] if c['character_id']=='caleb')
    ref=Path(args.reference)
    references={'__SCENE_REF__':ref}
    if args.character_reference:
        references['__CHARACTER_REF__']=Path(args.character_reference)
    for path in references.values():
        with Image.open(path) as im: im.verify()
    prompt=(
      'Transform Image 1 into ONE colored anime storyboard page containing exactly SIX '
      'equal landscape panels in TWO columns and THREE rows. Thin straight white gutters. '
      'Reading order left-to-right, top-to-bottom. Every panel depicts the SAME continuous '
      'five-second quiet moment from the SAME locked side-view camera. '
      'Image 1 is the approved setting, costume, identity and pose reference. '
      + ('Image 2 is the character identity reference; preserve Image 1 clothing and setting. ' if args.character_reference else '')
      + 'Keep Caleb on the right facing left, seated with arms on bent knees. '
      'Preserve the reference face, short hair, coat, boots, floorboards, posts and camera. '
      'No extra characters or props. Only tiny breathing and eye changes between panels. '
      'Panel 1 resting; panel 2 tiny inhale; panel 3 tiny exhale; panel 4 eyes shift slightly; '
      'panel 5 gentle blink; panel 6 eyes reopen at rest. His mouth remains CLOSED in every panel. '
      'No speech bubbles, lettering, labels or captions. No visible editing patches. '
      f"Character description: {char['visual_description']}. "
      f"Setting: {scene['location']}. Lighting: {scene['lighting']}. "
      f"Style: {bible['style_prompt']}. "
      'This test uses internal narration, not visible speech. Acting context only, do not print: '
      + str(shot.get('dialogue_text') or '') + '. Quiet and tired. '
      'Do not depict later scene events such as standing, walking or meeting another character.'
    )
    graph=make_graph(prompt,bool(args.character_reference))
    with urllib.request.urlopen(args.worker+'/object_info',timeout=30) as r: nodes=json.load(r)
    for n in graph.values():
        kind=n['class_type']
        if kind not in nodes: raise ValueError('Missing node: '+kind)
        required=nodes[kind]['input'].get('required',{})
        if set(required)-set(n['inputs']):
            raise ValueError(f'{kind}: missing inputs {set(required)-set(n["inputs"])}')
        for field,value in n['inputs'].items():
            # Reference placeholders are resolved during image upload.
            if kind == 'LoadImage' and field == 'image' and value in references:
                continue
            choices=required.get(field,[None])[0]
            if isinstance(choices,list) and not isinstance(value,list) and value not in choices:
                raise ValueError(f'{kind}.{field}: unavailable value {value}')
    out=ep/'qwen_storyboard_tests'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    context={'shot':shot,'scene':scene,'character':char,'audio_mode':'internal_narration',
             'duration_seconds':5,'production_plan_unchanged':True,'prompt':prompt,
             'references':{k:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in references.items()},
             'status':'needs_visual_review','video_ready':False}
    (out/'request.json').write_text(json.dumps(context,indent=2))
    (out/'workflow.json').write_text(json.dumps(graph,indent=2))
    print('References connected:',', '.join(map(str,references.values())),flush=True)
    print('Rendering one Qwen storyboard page, 20 steps. No animation or audio generation.',flush=True)
    pool=ComfyWorkerPool(load_config('configs/runpod.yaml'),worker_urls=[args.worker])
    partial=out/'manga_page.partial.png'
    await pool._run_graph(graph,partial,local_images=references)
    with Image.open(partial) as im: im.verify()
    result=out/'manga_page.png'; partial.replace(result)
    print('COMPLETE:',result,flush=True)
    print('OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/'+result.relative_to('workspace').as_posix(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',default='workspace/shows/hex_west/ep01/pilot_assets/caleb_manga_anchor.png')
    p.add_argument('--character-reference',help='Optional separate identity image; omit conflicting older portraits')
    p.add_argument('--worker',default='http://127.0.0.1:8188')
    args=p.parse_args()
    from veriframe.jobs import production_lease
    with production_lease(): asyncio.run(main(args))
