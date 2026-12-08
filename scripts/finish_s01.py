"""Recover S01 once, save every attempt, and assemble an explicitly reviewable preview."""
import argparse
import asyncio
import json
from pathlib import Path

from veriframe.backends.comfy import ComfyWorkerPool
from veriframe.config import load_config
from veriframe.jobs import production_lease
from veriframe.recovery import recover_frame, digest, write_json
from veriframe.schema import ShotList, ShowBible
from veriframe.sound_plan import SoundCue, SceneSoundPlan, mix_scene
from veriframe.stages.critic import audit_frame, report_passes, extract_last_frame, detect_temporal_spike_frames
from veriframe.stages.editor import probe_duration, _run_ffmpeg, join_segments

class RecoveryPool(ComfyWorkerPool):
    def _load_workflow(self, filename):
        return super()._load_workflow('inpaint_recovery.json' if filename=='inpaint.json' else filename)

async def run(args):
    ep=Path('workspace/shows/hex_west/ep01')
    source=ep/'scene_pilots/6fa590d886f26588'
    out=ep/'scene_recovery/S01'
    out.mkdir(parents=True,exist_ok=True)
    def progress(message):
        print(message,flush=True)
        write_json(out/'status.json',{'status':message})
    cfg=load_config('configs/runpod.yaml')
    bible=ShowBible.model_validate_json((ep.parent/'show_bible.json').read_text())
    plan=ShotList.model_validate_json((source/'shot_list.json').read_text())
    if len(plan.shots)!=3: raise ValueError('Expected reviewed three-shot pilot plan')
    opening=ep/'motion_tests/20261207_215246/motion_test.mp4'
    reaction=ep/'scene_pilots/b3215fe9f01cc298/shot_2_raw.mp4'
    voice=ep/'previews/voice_test/caleb_directed.wav'
    ambience=ep/'previews/sound_mix_20261207_221929/rain_and_drips.wav'
    reference=ep/'pilot_assets/caleb_opening_reference.png'
    seeds=[source/f'shot_3_candidate_{i}.png' for i in (2,1)]
    for p in [opening,reaction,voice,ambience,reference,*seeds]:
        if not p.is_file(): raise FileNotFoundError(p)
    for c in bible.characters:
        if c.character_id=='caleb':
            c.reference_images=[str(reference)]
            c.visual_description='Teenage boy, short messy black hair, amber eyes, brown long coat, beige shirt, dark trousers and boots. Opening frame is the pilot identity reference; do not copy its pose.'
    shot=plan.shots[2]
    pool=RecoveryPool(cfg,worker_urls=['http://127.0.0.1:8188','http://127.0.0.1:8189'])
    threshold=max(0.90,cfg.render.pass_score_threshold)
    progress('Recovering shot 3; opening and reaction video will be reused')
    image,report=await recover_frame(cfg,pool,shot,bible,seeds,out/'images',progress,threshold=threshold)
    progress(f'Image passes at {report.score:.2f}; checking animation checkpoints')
    # Workflow/code/reference changes invalidate only new animation, not imported clips.
    import hashlib
    key=hashlib.sha256(json.dumps({'image':digest(image),'shot':shot.model_dump(),
        'cfg':cfg.model_dump(),'bible':bible.model_dump(),
        'critic':digest(Path(__import__('veriframe.stages.critic',fromlist=['x']).__file__)),
        'workflow':digest(Path('workflows/animate_hero.json' if shot.render_tier=='hero' else 'workflows/animate_workhorse.json'))},sort_keys=True).encode()).hexdigest()[:16]
    work=out/'animation'/key
    work.mkdir(parents=True,exist_ok=True)
    selected=None
    motion_flags=[]
    for attempt in range(2):
        raw=work/f'attempt_{attempt+1}.mp4'
        marker=work/f'attempt_{attempt+1}.json'
        state=json.loads(marker.read_text()) if marker.exists() else {}
        verified=raw.exists() and state.get('sha256')==digest(raw)
        if state.get('started') and not verified:
            progress(f'Animation attempt {attempt+1} interrupted or invalid; counted against retry budget')
            continue
        if not verified:
            write_json(marker,{'started':True})
            progress(f'Animating doorway, attempt {attempt+1}/2')
            temporary=work/f'attempt_{attempt+1}.partial.mp4'
            motion=shot.model_copy(update={'visual_prompt':''})
            await pool.animate_shot(motion,image,temporary,seed=9400+attempt)
            if await probe_duration(temporary)+0.02<shot.duration_sec:
                raise RuntimeError('Animator returned a short video')
            temporary.replace(raw)
            state={'started':True,'sha256':digest(raw)}
            write_json(marker,state)
        if 'end_report' not in state:
            ending=extract_last_frame(raw,work/f'exit_{attempt+1}.png')
            if not ending: raise RuntimeError('Could not read final frame')
            progress('Reviewing animation exit frame')
            report=await audit_frame(cfg,ending,shot,bible,prev_frame_path=image,check_palette=False)
            state['end_report']=report.model_dump()
            state['motion_spikes']=await asyncio.to_thread(detect_temporal_spike_frames,raw)
            write_json(marker,state)
        from veriframe.schema import CriticReport
        if report_passes(CriticReport.model_validate(state['end_report']),threshold):
            selected=raw
            motion_flags=state['motion_spikes']
            break
    if selected is None:
        raise RuntimeError(f'Both animation attempts need review: {work}. Saved assets retained.')
    progress('Assembling three shots and mixing the scene sound plan')
    clips=[opening,reaction,selected]
    durations=[await probe_duration(opening),plan.shots[1].duration_sec,shot.duration_sec]
    normalized=[]
    flags=[]
    for i,(clip,seconds) in enumerate(zip(clips,durations),1):
        if await probe_duration(clip)+0.02<seconds: raise RuntimeError(f'Shot {i} is too short')
        dst=out/f'cut_{i}.mp4'
        await _run_ffmpeg(['-i',str(clip),'-t',str(seconds),'-an','-vf',
            'scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=24,setsar=1',
            '-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(dst)])
        normalized.append(dst)
        flags.append({'shot':i,'frames':await asyncio.to_thread(detect_temporal_spike_frames,dst)})
    silent=out/'scene_silent.mp4'
    await join_segments(normalized,silent)
    total=await probe_duration(silent)
    voice_duration=await probe_duration(voice)
    if voice_duration+0.3>durations[0]: raise ValueError('Dialogue exceeds opening shot')
    sound_path=out/'sound_plan.json'
    if not sound_path.exists():
        sound=SceneSoundPlan(scene_id='S01',duration_sec=total,cues=[
            SoundCue(cue_id='caleb_opening',role='dialogue',description=plan.shots[0].dialogue_text or '',
                asset=str(voice),provenance='Qwen CustomVoice; user-approved audition',start_sec=0.3,duration_sec=voice_duration,fade_sec=0),
            SoundCue(cue_id='rain_drips',role='ambience',description='Continuous rain and occasional drips across all cuts',
                asset=str(ambience),provenance='Procedurally synthesized audition bed',duration_sec=total,loop=True),
        ])
        sound_path.write_text(sound.model_dump_json(indent=2))
    sound=SceneSoundPlan.model_validate_json(sound_path.read_text())
    final=await mix_scene(silent,sound,out/'S01_sound_preview.mp4')
    write_json(out/'review.json',{'status':'preview_requires_human_review',
        'image_threshold':threshold,'motion_flags':flags,'new_animation_flags':motion_flags,
        'imports':[{'path':str(p),'sha256':digest(p),'approval':'prior audition; not newly QC-approved'} for p in [opening,reaction]],
        'video_sha256':digest(final),'sound_plan':str(sound_path),
        'limitations':['Character references guide critic, not text-to-image generator.',
            'No lip sync. No music cue requested for this opening.',
            'Preview does not approve production shots or prove episode-wide consistency.']})
    progress('PILOT READY: inspect the assembled preview; production statuses unchanged')
    print('OPEN: https://joc4mnx3a01xc0-8000.proxy.runpod.net/media/'+final.relative_to('workspace').as_posix(),flush=True)

if __name__=='__main__':
    if Path.cwd()!=Path('/workspace/veriframe'): raise SystemExit('Run from /workspace/veriframe')
    parser=argparse.ArgumentParser()
    args=parser.parse_args()
    try:
        with production_lease(): asyncio.run(run(args))
    except Exception as exc:
        write_json(Path('workspace/shows/hex_west/ep01/scene_recovery/S01/status.json'),{'status':'needs_review','error':str(exc)})
        raise
