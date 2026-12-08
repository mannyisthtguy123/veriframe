import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from PIL import Image
from veriframe import recovery
from veriframe.schema import CriticReport, CriticDefect, ShotSpec, ShowBible
from veriframe.sound_plan import SceneSoundPlan, SoundCue, mix_scene

@pytest.fixture
def inputs(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    image=tmp_path/'candidate.png'
    Image.new('RGB',(64,64),'blue').save(image)
    shot=ShotSpec(shot_id='s1',scene_id='S01',duration_sec=5,camera_motion='static',framing='medium',visual_prompt='two people')
    bible=ShowBible(show_id='test',title='t',style_prompt='anime',negative_prompt='',characters=[])
    cfg=SimpleNamespace(render=SimpleNamespace(pass_score_threshold=.9),model_dump=lambda:{'test':1})
    return image,shot,bible,cfg

def report(passed=False):
    return CriticReport(passed=passed,score=.95 if passed else .6,defects=[] if passed else [CriticDefect(defect_id='D01',defect_type='composition',scope='local',severity='moderate',bbox_2d=[2,2,30,30],description='extra person',repair_prompt='remove extra person')])

def test_repair_and_resume_without_gpu_repeat(inputs,tmp_path,monkeypatch):
    image,shot,bible,cfg=inputs
    audit=AsyncMock(side_effect=[report(),report(True)])
    monkeypatch.setattr(recovery,'audit_frame',audit)
    async def paint(*args):
        p=tmp_path/'fixed.png'; Image.new('RGB',(64,64),'green').save(p); return p
    pool=SimpleNamespace(inpaint_region=AsyncMock(side_effect=paint),render_keyframe=AsyncMock())
    a=asyncio.run(recovery.recover_frame(cfg,pool,shot,bible,[image],tmp_path/'run'))
    b=asyncio.run(recovery.recover_frame(cfg,pool,shot,bible,[image],tmp_path/'run'))
    assert a[0]==b[0]
    assert pool.inpaint_region.await_count==1
    assert audit.await_count==2

def test_budget_persists_across_restarts(inputs,tmp_path,monkeypatch):
    image,shot,bible,cfg=inputs
    monkeypatch.setattr(recovery,'audit_frame',AsyncMock(return_value=report()))
    async def paint(*args): return image
    pool=SimpleNamespace(inpaint_region=AsyncMock(side_effect=paint),render_keyframe=AsyncMock())
    for _ in range(2):
        with pytest.raises(RuntimeError,match='budget exhausted'):
            asyncio.run(recovery.recover_frame(cfg,pool,shot,bible,[image],tmp_path/'run',max_repairs=1,max_regenerations=0))
    assert pool.inpaint_region.await_count==1

def test_reference_change_invalidates_review(inputs,tmp_path):
    image,shot,bible,cfg=inputs
    before=recovery.context_key(cfg,shot,bible)
    shot.visual_prompt='one person'
    assert before!=recovery.context_key(cfg,shot,bible)

def cue(**kw):
    return SoundCue(cue_id='voice',role='dialogue',description='hi',asset='voice.wav',provenance='test',duration_sec=1,**kw)

def test_sound_schema_rejects_bad_timeline():
    with pytest.raises(ValueError): SceneSoundPlan(scene_id='S01',duration_sec=.5,cues=[cue()])
    with pytest.raises(ValueError): SceneSoundPlan(scene_id='S01',duration_sec=2,cues=[cue(loop=True)])
    with pytest.raises(ValueError): SceneSoundPlan(scene_id='S01',duration_sec=2,cues=[cue(),cue()])

def test_real_mix(tmp_path):
    import subprocess
    from veriframe.stages.editor import probe_duration
    def ff(*args): subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y',*args],check=True)
    video=tmp_path/'video.mp4'; voice=tmp_path/'voice.wav'; bed=tmp_path/'bed.wav'
    ff('-f','lavfi','-i','color=c=blue:s=64x64:r=24:d=2','-c:v','libx264',str(video))
    ff('-f','lavfi','-i','sine=frequency=300:duration=1',str(voice))
    ff('-f','lavfi','-i','anoisesrc=amplitude=0.01:duration=1',str(bed))
    plan=SceneSoundPlan(scene_id='S01',duration_sec=2,cues=[
        SoundCue(cue_id='v',role='dialogue',description='test',asset=str(voice),provenance='synthetic',duration_sec=1,start_sec=.25),
        SoundCue(cue_id='b',role='ambience',description='rain',asset=str(bed),provenance='synthetic',duration_sec=2,loop=True)])
    out=tmp_path/'mix.mp4'
    asyncio.run(mix_scene(video,plan,out))
    assert abs(asyncio.run(probe_duration(out))-2)<.1
    plan.cues[0].asset=str(tmp_path/'missing.wav')
    with pytest.raises(FileNotFoundError): asyncio.run(mix_scene(video,plan,tmp_path/'missing.mp4'))
