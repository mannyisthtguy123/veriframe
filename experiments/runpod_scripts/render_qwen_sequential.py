"""Sequential Qwen panels: anchor -> frame 1 -> frame 2 ... -> one manga page."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import urllib.request
from PIL import Image

BEATS = [
    "Establish the reference seated pose. Eyes lowered, mouth closed.",
    "A very small inhale. Shoulders rise only slightly. Keep mouth closed.",
    "A very small exhale. Shoulders settle. Keep the same full-body framing and closed mouth.",
    "Eyes glance slightly upward. Head and body stay almost still. Mouth closed.",
    "One gentle blink: eyelids close. No other pose change. Mouth closed.",
    "Eyelids reopen; eyes settle. Remain seated with mouth closed."
]

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save_json(p,data):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2)); tmp.replace(p)

def prompt_for(index,beat,context):
    fixed=("Produce ONE borderless 16:9 anime frame, never a page, grid or collage. "
           "Preserve the input image's exact camera, framing, character identity, clothing, "
           "boots, background geometry and lighting. No closeups, camera changes, extra people, "
           "new objects, text or speech bubbles. Lips together, mouth closed. ")
    if index==0:
        return fixed+"Image 1 is the approved opening reference. "+context+" Current moment: "+beat
    return (fixed+"Image 1 is the immediately preceding generated frame. "
            "Advance only this small action; do not redesign the scene. Next moment: "+beat)

def compose(paths,page):
    w,h,g=640,360,8
    canvas=Image.new('RGB',(2*w+3*g,3*h+4*g),'white'); boxes=[]
    for i,path in enumerate(paths):
        with Image.open(path) as im: panel=im.convert('RGB').resize((w,h),Image.Resampling.LANCZOS)
        x,y=g+i%2*(w+g),g+i//2*(h+g)
        canvas.paste(panel,(x,y)); boxes.append([x,y,x+w,y+h])
    tmp=page.with_suffix('.partial.png'); canvas.save(tmp); tmp.replace(page)
    return boxes

async def generate(pool,anchor,out,beats,context):
    out.mkdir(parents=True,exist_ok=True)
    previous=anchor; paths=[]
    for i,beat in enumerate(beats):
        prompt=prompt_for(i,beat,context)
        graph=make_graph(prompt)
        graph['10']['inputs']['seed']=837211+i
        request={'parent_path':str(previous),'parent_sha256':digest(previous),'graph':graph}
        signature=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
        panel=out/f'panel_{i+1:02d}.png'; receipt=out/f'panel_{i+1:02d}.json'
        cached=False
        if panel.exists() and receipt.exists():
            record=json.loads(receipt.read_text())
            cached=record.get('request_sha256')==signature and record.get('sha256')==digest(panel)
        if not cached:
            print(f'Panel {i+1}/6 reference: {previous}',flush=True)
            save_json(out/f'panel_{i+1:02d}_request.json',request)
            tmp=out/f'panel_{i+1:02d}.partial.png'
            await pool._run_graph(graph,tmp,local_images={'__SCENE_REF__':previous})
            with Image.open(tmp) as im:
                if im.size!=(1280,720): raise ValueError(f'Unexpected panel dimensions: {im.size}')
                im.verify()
            tmp.replace(panel)
            save_json(receipt,{'request_sha256':signature,'sha256':digest(panel),
                              'reference':str(previous),'reference_sha256':request['parent_sha256'],'direction':beat})
        else: print(f'Panel {i+1}/6: reusing verified frame',flush=True)
        # Only this generated image is uploaded on the NEXT request.
        previous=panel
        paths.append(panel)
    page=out/'manga_page.png'; boxes=compose(paths,page)
    save_json(out/'manifest.json',{'status':'needs_visual_review','video_ready':False,
        'shot_id':'ep01_sc01_sh01','page':str(page),'page_sha256':digest(page),
        'duration_seconds':5,'audio_mode':'internal_narration',
        'reference_strategy':'previous_generated_frame_only_after_panel_1',
        'panels':[{'path':str(p),'sha256':digest(p),'box':boxes[i],
                   'time_seconds':i,'direction':beats[i]} for i,p in enumerate(paths)]})
    return page

def make_graph(prompt,second_reference=False):
    def node(kind,**inputs): return {'class_type':kind,'inputs':inputs}
    g={
      '1':node('UNETLoader',unet_name='qwen_image_edit_2509_fp8_e4m3fn.safetensors',weight_dtype='default'),
      '2':node('CLIPLoader',clip_name='qwen_2.5_vl_7b_fp8_scaled.safetensors',type='qwen_image'),
      '3':node('VAELoader',vae_name='qwen_image_vae.safetensors'),
      '4':node('LoadImage',image='__SCENE_REF__'),
      '5':node('TextEncodeQwenImageEditPlus',clip=['2',0],vae=['3',0],image1=['4',0],prompt=prompt),
      '6':node('TextEncodeQwenImageEditPlus',clip=['2',0],vae=['3',0],image1=['4',0],prompt=''),
      '7':node('EmptySD3LatentImage',width=1280,height=720,batch_size=1),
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
    anchor=Path(args.reference)
    with Image.open(anchor) as im: im.verify()
    shot=json.loads((ep/'shot_list.json').read_text())['shots'][0]
    if shot['shot_id']!='ep01_sc01_sh01' or shot['characters_present']!=['caleb']:
        raise ValueError('This test is restricted to the Caleb-only opening')
    scenes=json.loads((ep/'episode_script.json').read_text())['scenes']
    scene=next(s for s in scenes if s['scene_id']==shot['scene_id'])
    # The approved image is authoritative for appearance; do not reintroduce the
    # contradictory old portrait or new coat patches via a text description.
    context=(f"Location: {scene['location']}. Lighting: {scene['lighting']}. "
             "Caleb is cold and tired. Use the reference appearance and seated pose. "
             "Internal narration, not visible speech. Do not depict later scene actions. ")
    beats=json.loads(Path(args.beats).read_text()) if args.beats else BEATS
    if len(beats)!=6 or not all(isinstance(b,str) and b.strip() for b in beats):
        raise ValueError('Exactly six nonempty panel instructions required')
    graph=make_graph(prompt_for(0,beats[0],context))
    with urllib.request.urlopen(args.worker+'/object_info',timeout=30) as r: nodes=json.load(r)
    for n in graph.values():
        kind=n['class_type']
        if kind not in nodes: raise ValueError('Missing node: '+kind)
        required=nodes[kind]['input'].get('required',{})
        if set(required)-set(n['inputs']): raise ValueError('Required inputs changed for '+kind)
        for field,value in n['inputs'].items():
            if kind=='LoadImage' and field=='image': continue
            choices=required.get(field,[None])[0]
            if isinstance(choices,list) and not isinstance(value,list) and value not in choices:
                raise ValueError(f'Unavailable {kind}.{field}: {value}')
    if args.delete_latest_page:
        candidates=list((ep/'qwen_storyboard_tests').glob('*/manga_page.png'))
        if candidates:
            target=max(candidates,key=lambda p:p.stat().st_mtime)
            if target.is_symlink(): raise ValueError('Refusing deletion of symlink')
            target.unlink()
            print('Deleted latest failed Qwen page:',target,flush=True)
        else: print('No old Qwen page remains.',flush=True)
    spec={'anchor_sha256':digest(anchor),'beats':beats,'context':context,'code':digest(__file__)}
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    out=ep/'qwen_sequential_tests'/key
    out.mkdir(parents=True,exist_ok=True)
    save_json(out/'request.json',dict(spec,shot=shot,scene=scene,audio_mode='internal_narration',
                                     pilot_duration_seconds=5,production_plan_unchanged=True))
    pool=ComfyWorkerPool(load_config('configs/runpod.yaml'),worker_urls=[args.worker])
    page=await generate(pool,anchor,out,beats,context)
    print('COMPLETE:',page,flush=True)
    print('OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/'+page.relative_to('workspace').as_posix(),flush=True)
    print('Six sequential references used. Review continuity before video; no animation started.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',default='workspace/shows/hex_west/ep01/pilot_assets/caleb_manga_anchor.png')
    p.add_argument('--beats',help='Optional JSON array of six panel directions')
    p.add_argument('--worker',default='http://127.0.0.1:8188')
    p.add_argument('--delete-latest-page',action='store_true')
    args=p.parse_args()
    from veriframe.jobs import production_lease
    with production_lease(): asyncio.run(main(args))
