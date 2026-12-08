"""Run from /workspace/veriframe. Separate scene audition; never approves production shots."""
import asyncio
import hashlib
import json
import subprocess
from pathlib import Path

from veriframe.config import load_config
from veriframe.jobs import production_lease
from veriframe.schema import ShotList, ShowBible
from veriframe.backends.comfy import ComfyWorkerPool
from veriframe.stages.critic import audit_frame, detect_temporal_spike_frames, report_passes

EP = Path('workspace/shows/hex_west/ep01')

def duration(path):
    r = subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','json',str(path)],check=True,capture_output=True,text=True)
    return float(json.loads(r.stdout)['format']['duration'])

def ff(args):
    subprocess.run(['ffmpeg','-y','-nostdin','-hide_banner','-loglevel','error',*map(str,args)],check=True)

def save(path, value):
    path.write_text(json.dumps(value,indent=2))

async def main():
    cfg=load_config('configs/runpod.yaml')
    bible=ShowBible.model_validate_json((EP.parent/'show_bible.json').read_text())
    plan=ShotList.model_validate_json((EP/'shot_list.json').read_text())
    original=[s for s in plan.shots if s.scene_id==plan.shots[0].scene_id]
    if len(original)!=3:
        raise RuntimeError('Expected the three reviewed S01 shots. Nothing changed.')
    opening=EP/'motion_tests/20261207_215246/motion_test.mp4'
    voice=EP/'previews/voice_test/caleb_directed.wav'
    bed=EP/'previews/sound_mix_20261207_221929/rain_and_drips.wav'
    for p in (opening,voice,bed):
        if not p.is_file(): raise RuntimeError(f'Missing approved audition asset: {p}')
    first_seconds=duration(opening)
    if duration(voice)+0.65>first_seconds:
        raise RuntimeError('Voice no longer fits the opening. Review timing first.')
    shots=[s.model_copy(deep=True) for s in original]
    shots[0].duration_sec=first_seconds
    for s,seconds in zip(shots[1:],(4.0,5.0)):
        s.duration_sec=seconds
        s.continue_previous_shot=False
        s.render_tier='hero'  # same tested video backend as the opening
        s.camera_motion='locked camera'
        if s.dialogue_text:
            raise RuntimeError('Unexpected dialogue in silent reaction/arrival shots.')
    shots[1].visual_prompt=(
        '1boy, solo, teenage boy, messy black hair, amber eyes, brown long coat, beige shirt, '
        'close-up, face and shoulders, seated beneath low wooden floorboards, night, rain in background, '
        'cold blue lighting, faint amber light from screen right on cheek, tired expression, '
        '1880s western frontier, anime screencap, detailed background')
    shots[1].motion_prompt=(
        'Fixed camera. Caleb lifts his gaze slightly toward screen right as warm light catches his cheek. '
        'He remains seated. Subtle breathing. Preserve face, hair, coat and fixed wooden background. '
        'No standing, walking, new objects or scene transitions.')
    # S01_DOORWAY_FIX_V1
    shots[2].framing = "over_shoulder"
    shots[2].visual_prompt = (
        "1boy, 1woman, exactly two people, medium shot, over shoulder, "
        "boy seen from behind in left foreground, short messy black hair, "
        "brown long coat, facing right toward woman, "
        "woman in right midground facing left toward boy, dark hair in bun, "
        "(burgundy Victorian dress:1.25), white collar, dark apron, "
        "one open kitchen doorway, (warm amber interior lighting:1.25), "
        "warm light on boy's shoulder, cold blue rainy alley outside, "
        "wooden western saloon, 1880s frontier, anime screencap"
    )
    shots[2].motion_prompt = (
        "Fixed camera. Caleb remains at the threshold with his back toward "
        "the camera. Mara looks toward him and slightly tilts her head. "
        "Gentle breathing and steady rain outside. Preserve both people, "
        "clothing, doorway and warm interior lighting. "
        "No walking, additional people, new objects or scene transitions."
    )
    for s in shots[1:]:
        s.negative_prompt='collage, panels, text, watermark, modern clothing, extra people, extra limbs, fused limbs, deformed hands'
    shots[2].negative_prompt += (
        ", crowd, third person, background people, duplicate person, "
        "multiple doorways, blue interior lighting"
    )
    for character in bible.characters:
        if character.character_id == "caleb":
            character.reference_images = [
                str(EP / "pilot_assets/caleb_opening_reference.png")
            ]
            character.visual_description = (
                "Teenage frontier boy, short messy black hair, amber eyes, "
                "weathered brown long coat, beige shirt, dark trousers and boots. "
                "Use the seated opening reference for appearance, not pose."
            )
    pilot=ShotList(episode_id='ep01',shots=shots)
    sound={
        'scene_id':'S01','purpose':'audition, not production approval',
        'summary':'Caleb shelters from rain, notices warm light, then arrives at the rear kitchen doorway. Travel is elided by the cut.',
        'dialogue':[{'shot_id':shots[0].shot_id,'offset_sec':0.3,'file':str(voice),'text':shots[0].dialogue_text}],
        'ambience':[{'cue_id':'rain_and_drips','file':str(bed),'start_sec':0,'end':'scene_end','continuous_across_cuts':True,'gain_db':0}],
        'effects':[], 'music':[],
        'music_note':'Deliberately no score in the opening. Add licensed or generated music as an explicit file cue later.'}
    fingerprint=hashlib.sha256()
    fingerprint.update(Path(__file__).read_bytes())
    fingerprint.update(pilot.model_dump_json().encode())
    fingerprint.update(cfg.model_dump_json().encode())
    fingerprint.update(bible.model_dump_json().encode())
    for p in [opening,voice,bed,*sorted(Path('workflows').glob('*.json'))]:
        fingerprint.update(p.read_bytes())
    for c in bible.characters:
        for ref in c.reference_images:
            fingerprint.update(Path(ref).read_bytes())
    out=EP/'scene_pilots'/fingerprint.hexdigest()[:16]
    out.mkdir(parents=True,exist_ok=True)
    save(out/'sound_plan.json',sound)
    (out/'shot_list.json').write_text(pilot.model_dump_json(indent=2))
    pool=ComfyWorkerPool(cfg,worker_urls=['http://127.0.0.1:8188','http://127.0.0.1:8189'])
    clips=[opening]
    for index,shot in enumerate(shots[1:],2):
        if index == 2:
            preserved = EP / "scene_pilots/b3215fe9f01cc298/shot_2_raw.mp4"
            if duration(preserved) + 0.02 < shot.duration_sec:
                raise RuntimeError("Saved shot 2 is too short.")
            print("Reusing saved shot 2 video; no rerender.", flush=True)
            clips.append(preserved)
            save(out / "shot_2_reuse.json", {
                "source": str(preserved),
                "note": "Reused from prior pilot; requires scene-level human review."
            })
            continue
        frame=out/f'shot_{index}.png'
        approved=out/f'shot_{index}_frame_qc.json'
        if not(frame.exists() and approved.exists()):
            choices=[]
            for attempt in range(2):
                candidate=out/f'shot_{index}_candidate_{attempt+1}.png'
                print(f'Shot {index}/3: image candidate {attempt+1}',flush=True)
                if not candidate.exists():
                    await pool.render_keyframe(shot,candidate,seed=9200+index*10+attempt)
                report=await audit_frame(cfg,candidate,shot,bible,check_palette=False)
                save(candidate.with_suffix('.json'),report.model_dump())
                if report_passes(report,cfg.render.pass_score_threshold):
                    choices.append((report.score,candidate,report))
            if not choices:
                raise RuntimeError(f'Shot {index} images need review. Saved in {out}; rerun reuses them.')
            _,selected,report=max(choices,key=lambda item:item[0])
            frame.write_bytes(selected.read_bytes())
            save(approved,report.model_dump())
        raw=out/f'shot_{index}_raw.mp4'
        if not raw.exists():
            motion=shot.model_copy(update={'visual_prompt':''})
            print(f'Shot {index}/3: rendering {shot.duration_sec}s',flush=True)
            await pool.animate_shot(motion,frame,raw,seed=9300+index)
        if duration(raw)+0.02<shot.duration_sec:
            raise RuntimeError(f'Short output: {raw}')
        clips.append(raw)
    normalized=[]
    for index,(clip,shot) in enumerate(zip(clips,shots),1):
        dst=out/f'cut_{index}.mp4'
        ff(['-i',clip,'-t',shot.duration_sec,'-an','-vf',
            'scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=24,setsar=1',
            '-c:v','libx264','-crf','18','-pix_fmt','yuv420p',dst])
        spikes=await asyncio.to_thread(detect_temporal_spike_frames,dst)
        save(out/f'cut_{index}_motion_review.json',{'spike_frames':spikes,'requires_human_review':True})
        normalized.append(dst)
    listing=out/'cuts.txt'
    listing.write_text('\n'.join("file '"+str(p.resolve())+"'" for p in normalized))
    silent=out/'scene_silent.mp4'
    ff(['-f','concat','-safe','0','-i',listing,'-c','copy',silent])
    total=duration(silent)
    final=out/'S01_sound_preview.mp4'
    ff(['-i',silent,'-i',voice,'-stream_loop','-1','-i',bed,'-filter_complex',
        '[1:a]highpass=f=70,loudnorm=I=-18:TP=-2:LRA=7,adelay=300:all=1,apad,asplit=2[v][key];'
        '[2:a][key]sidechaincompress=threshold=0.025:ratio=3:attack=20:release=300[b];'
        '[v][b]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.89:level=false[a]',
        '-map','0:v:0','-map','[a]','-t',total,'-c:v','copy','-c:a','aac','-b:a','192k','-ar','48000','-ac','2','-movflags','+faststart',final])
    print('PILOT READY: human review required; production statuses unchanged.',flush=True)
    print(f'Scene length: {total:.2f}s. No speech or music added beyond the saved sound plan.')
    print('OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/'+final.relative_to('workspace').as_posix())

if __name__=='__main__':
    if Path.cwd()!=Path('/workspace/veriframe'):
        raise SystemExit('First run: cd /workspace/veriframe')
    with production_lease():
        asyncio.run(main())
