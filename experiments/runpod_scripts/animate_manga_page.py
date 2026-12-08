"""Experimental six-keyframe LTX render. Leaves production state untouched."""
import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path
import urllib.request


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_graph(template, model, indices):
    from veriframe.backends.comfy import _inject_placeholders
    expected={'1':'CheckpointLoaderSimple','3':'LoadImage','6':'LTXVImgToVideo',
              '7':'LTXVConditioning','8':'LTXVScheduler','10':'SamplerCustom','11':'VAEDecode'}
    for key,kind in expected.items():
        if template.get(key,{}).get('class_type') != kind:
            raise ValueError(f'Workflow differs at node {key}; no render queued')
    if len(indices)!=6 or indices[0]!=0 or indices[-1]!=120 or sorted(set(indices))!=indices:
        raise ValueError('Expected six increasing guide indices from 0 through 120')
    graph=_inject_placeholders(copy.deepcopy(template),{
        '__MODEL__':model,'__IMAGE__':'__PANEL_0__',
        '__WIDTH__':1024,'__HEIGHT__':576,'__FRAMES__':121,'__FPS__':24,'__SEED__':9217,
        '__PROMPT__':'A continuous fixed-camera anime shot. A seated boy in a brown coat rests his arms on his knees under wooden shelter at night. His lips stay closed, his jaw still. Tiny breathing and a gentle blink. Rain falls behind him. Maintain the supplied character, clothing, architecture and composition throughout.',
        '__NEGATIVE_PROMPT__':'talking, open mouth, teeth, lip movement, camera movement, cuts, collage, panel borders, extra people, morphing, warped limbs',
    })
    graph['6']['inputs']['strength']=1.0
    previous='6'
    for i in range(1,6):
        loader=str(100+i); guide=str(200+i)
        graph[loader]={'class_type':'LoadImage','inputs':{'image':f'__PANEL_{i}__'}}
        graph[guide]={'class_type':'LTXVAddGuide','inputs':{
            'positive':[previous,0],'negative':[previous,1],'latent':[previous,2],
            'vae':['1',2],'image':[loader,0],'frame_idx':indices[i],'strength':1.0}}
        previous=guide
    graph['7']['inputs'].update(positive=[previous,0],negative=[previous,1])
    graph['10']['inputs']['latent_image']=[previous,2]
    # Scheduler sees original video dimensions; guides are removed after sampling.
    graph['300']={'class_type':'LTXVCropGuides','inputs':{
        'positive':['7',0],'negative':['7',1],'latent':['10',0]}}
    graph['11']['inputs']['samples']=['300',2]
    return graph


async def run(args):
    from PIL import Image
    from veriframe.config import load_config
    from veriframe.backends.comfy import ComfyWorkerPool
    manifest_path=Path(args.manifest)
    manifest=json.loads(manifest_path.read_text())
    panels=manifest['panels']
    if len(panels)!=6 or manifest['duration_seconds']!=5:
        raise ValueError('This opening test requires six panels over five seconds')
    if manifest.get('audio_mode')!='internal_narration':
        raise ValueError('This test uses silent closed-mouth direction only')
    paths=[Path(panel['path']) for panel in panels]
    page=Path(manifest['page'])
    if sha(page)!=manifest['page_sha256']:
        raise ValueError('Storyboard page changed; regenerate manifest before rendering')
    for panel,path in zip(panels,paths):
        if sha(path)!=panel['sha256']:
            raise ValueError(f'Panel differs from reviewed page: {path}')
        with Image.open(path) as im: im.verify()
    indices=[round(p['time_seconds']*24) for p in panels]
    cfg=load_config('configs/runpod.yaml')
    template=json.loads(Path('workflows/animate_workhorse.json').read_text())
    graph=make_graph(template,cfg.models.video_workhorse,indices)
    with urllib.request.urlopen(args.worker+'/object_info',timeout=30) as response:
        nodes=json.load(response)
    for node in graph.values():
        kind=node['class_type']
        if kind not in nodes: raise ValueError(f'Missing node {kind}; no render queued')
        required=nodes[kind].get('input',{}).get('required',{})
        missing=set(required)-set(node['inputs'])
        if missing: raise ValueError(f'{kind} requires {sorted(missing)}; no render queued')
    for node,key in [('1','ckpt_name'),('2','clip_name')]:
        value=graph[node]['inputs'][key]
        choices=nodes[graph[node]['class_type']]['input']['required'][key][0]
        if isinstance(choices,list) and value not in choices:
            raise ValueError(f'Model not installed: {value}; no render queued')
    key=hashlib.sha256(json.dumps({'graph':graph,'panels':[p['sha256'] for p in panels]},sort_keys=True).encode()).hexdigest()[:16]
    out=manifest_path.parent/'video_tests'/key
    out.mkdir(parents=True,exist_ok=True)
    (out/'workflow.json').write_text(json.dumps(graph,indent=2))
    video=out/'manga_motion.mp4'
    receipt=out/'complete.json'
    if video.exists() and receipt.exists() and json.loads(receipt.read_text()).get('sha256')==sha(video):
        print('Reusing completed test.',flush=True)
    else:
        print('Rendering 121 frames with guides at '+str(indices)+'. No audio.',flush=True)
        pool=ComfyWorkerPool(cfg,worker_urls=[args.worker])
        partial=out/'manga_motion.partial.mp4'
        await pool._run_graph(graph,partial,local_images={f'__PANEL_{i}__':p for i,p in enumerate(paths)})
        from veriframe.stages.editor import probe_duration
        duration=await probe_duration(partial)
        if not 4.9<=duration<=5.2: raise ValueError(f'Unexpected duration {duration}; partial preserved')
        partial.replace(video)
        receipt.write_text(json.dumps({'sha256':sha(video),'duration':duration,'status':'needs_visual_review'},indent=2))
    print('COMPLETE:',video,flush=True)
    print('OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/'+video.relative_to('workspace').as_posix(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--worker',default='http://127.0.0.1:8188')
    args=p.parse_args()
    from veriframe.jobs import production_lease
    with production_lease(): asyncio.run(run(args))
