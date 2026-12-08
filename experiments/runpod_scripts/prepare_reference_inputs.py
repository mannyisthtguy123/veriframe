"""Clear the failed text-only pages and audit complete shot context. No GPU generation."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime
import urllib.request


def asset(name):
    p=Path(name)
    return {'path':str(p),'exists':p.is_file(),
            'sha256':hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None}


def shot_context(shot,scene,characters,style,setting):
    problems=[]; cast=[]
    for cid in shot.get('characters_present',[]):
        c=characters.get(cid)
        if c is None:
            problems.append(f'Unknown character: {cid}'); continue
        refs=[asset(p) for p in c.get('reference_images',[])]
        if not refs or any(not r['exists'] for r in refs):
            problems.append(f'Missing character reference: {cid}')
        cast.append({'character_id':cid,'name':c['name'],'appearance':c['visual_description'],
                     'image_inputs':refs,'voice_id':cid,'voice_reference':c.get('voice_ref_path')})
    if scene is None:
        problems.append('Scene missing from episode_script.json')
    speaker=shot.get('speaker_id')
    if speaker and speaker not in characters: problems.append(f'Unknown speaker: {speaker}')
    if shot.get('dialogue_text'):
        problems.append('Set audio_mode explicitly: spoken or internal_narration; do not infer from dialogue')
    setting_assets=[asset(p) for p in setting]
    if not setting_assets or any(not a['exists'] for a in setting_assets):
        problems.append('Needs approved setting image(s) for visual continuity')
    return {'shot_id':shot['shot_id'],'scene_id':shot['scene_id'],
        'duration_sec':shot['duration_sec'],'framing':shot['framing'],
        'camera_motion':shot['camera_motion'],'visual_prompt':shot['visual_prompt'],
        'motion_prompt':shot.get('motion_prompt'),'style':style,
        'cast':cast,'scene':scene,'setting_image_inputs':setting_assets,
        'audio':{'speaker_id':speaker,'text':shot.get('dialogue_text'),
                 'mode':None if shot.get('dialogue_text') else 'silent',
                 'scene_dialogue_with_delivery_cues':(scene or {}).get('dialogue',[])},
        'storyboard':{'panels':6,'columns':2,'rows':3,'same_shot_only':True},
        'blocking_issues':problems,'render_ready':False,
        'backend_status':'Multi-reference backend not installed or verified by this preparation script'}


def main(args):
    from veriframe.jobs import production_lease
    ep=Path('workspace/shows/hex_west/ep01')
    with production_lease():
        bible=json.loads((ep.parent/'show_bible.json').read_text())
        plan=json.loads((ep/'shot_list.json').read_text())
        script=json.loads((ep/'episode_script.json').read_text())
        chars={c['character_id']:c for c in bible['characters']}
        scenes={s['scene_id']:s for s in script['scenes']}
        # Optional explicit scene->reference-path list. Never guess an unrelated asset.
        locations=ep/'setting_references.json'
        settings=json.loads(locations.read_text()) if locations.exists() else {}
        requests=[shot_context(s,scenes.get(s['scene_id']),chars,bible['style_prompt'],
                              settings.get(s['scene_id'],[])) for s in plan['shots']]
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out=ep/'reference_input_audits'/stamp; out.mkdir(parents=True)
        (out/'shot_inputs.json').write_text(json.dumps(requests,indent=2))
        if args.delete_failed_pages:
            failed=ep/'manga_pages_fresh'
            if failed.is_symlink(): raise SystemExit('Unexpected symlink; deletion refused')
            if failed.exists():
                # Preserve prompts/logs, delete only images from this failed text-only experiment.
                for p in failed.rglob('*.png'):
                    if not p.is_symlink():
                        p.unlink(); print('Deleted failed image:',p,flush=True)
        print('SHOT 1 INPUTS:',flush=True)
        print(json.dumps(requests[0],indent=2),flush=True)
        print('All shot contexts saved:',out/'shot_inputs.json',flush=True)
        try:
            with urllib.request.urlopen('http://127.0.0.1:8188/object_info',timeout=20) as r:
                nodes=json.load(r)
            print('Multi-reference node:', 'TextEncodeQwenImageEditPlus' in nodes)
            for kind,key in [('UNETLoader','unet_name'),('CLIPLoader','clip_name'),('VAELoader','vae_name')]:
                print(kind, nodes.get(kind,{}).get('input',{}).get('required',{}).get(key))
        except Exception as exc: print('Model inventory unavailable:',str(exc))
        print('No generation started. No script, references, audio or model files deleted.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delete-failed-pages',action='store_true')
    main(parser.parse_args())
