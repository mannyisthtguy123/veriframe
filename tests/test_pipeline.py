import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from veriframe.config import load_config
from veriframe.schema import (ShotSpec, ShotList, ShowBible, CharacterRef,
                              CriticReport, SceneBeat, DialogueLine)
from veriframe.production import segment_durations
from veriframe.stages.director import validate_scene_shots
from veriframe.stages.storyboard_sheet import format_shot_template
from veriframe.db import StateDB

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def cfg():
    return load_config(ROOT / 'configs/runpod.yaml')

@pytest.fixture
def bible():
    return ShowBible(show_id='test', title='Story', style_prompt='cel shading', negative_prompt='text',
        characters=[CharacterRef(character_id='caleb', name='Caleb', visual_description='brown coat'),
                    CharacterRef(character_id='mara', name='Mara', visual_description='burgundy dress')])

@pytest.fixture
def shot():
    return ShotSpec(shot_id='ep01_sc01_sh01', scene_id='sc01', duration_sec=5,
        camera_motion='static', framing='medium', characters_present=['caleb', 'mara'],
        speaker_id='caleb', dialogue_text='Please hand me the bread.',
        visual_prompt='Caleb reaches left toward the bread Mara holds on the right')


def test_dialogue_cannot_be_dropped_or_reassigned(shot, bible):
    scene = SceneBeat(scene_id='sc01', location='alley', lighting='lantern', summary='bread',
        target_duration_sec=5, dialogue=[DialogueLine(speaker_id='caleb', text=shot.dialogue_text)])
    validate_scene_shots(scene, [shot], bible)
    for update in ({'dialogue_text': 'Please.'}, {'speaker_id': 'mara'}):
        with pytest.raises(ValueError, match='Dialogue'):
            validate_scene_shots(scene, [shot.model_copy(update=update)], bible)


def test_prompt_keeps_action_both_characters_and_location(shot, bible):
    scene = SimpleNamespace(location='beneath the old wooden boardwalk', lighting='warm lantern')
    prompt = format_shot_template(shot, scene, bible)
    assert shot.visual_prompt in prompt
    assert 'brown coat' in prompt and 'burgundy dress' in prompt
    assert scene.location in prompt and scene.lighting in prompt


def test_segments_do_not_shorten_long_speech():
    durations = segment_durations(11.7, 6)
    assert sum(durations) == pytest.approx(11.7)
    assert max(durations) <= 6 and min(durations) > 5


def test_db_invalidates_artifacts_and_rejects_cross_episode_ids(tmp_path):
    db = StateDB(tmp_path/'state.db')
    db.upsert_shot('s1', 'ep01', 'sc1', 'old', 5)
    db.promote_frame_if_better('s1', 'old.png', .95)
    db.set_shot_video('s1', 'old.mp4')
    db.upsert_shot('s1', 'ep01', 'sc1', 'new', 5)
    row = db.get_shot('s1')
    assert row['video_path'] is None and row['best_frame_path'] is None
    with pytest.raises(ValueError):
        db.upsert_shot('s1', 'ep02', 'sc1', 'new', 5)


def test_critic_invalid_json_stops(cfg, shot, bible, tmp_path, monkeypatch):
    from PIL import Image
    from veriframe.stages import critic
    p = tmp_path/'frame.png'
    Image.new('RGB', (64,64)).save(p)
    chat = AsyncMock(return_value=SimpleNamespace(message=SimpleNamespace(content='not JSON')))
    monkeypatch.setattr(critic, 'AsyncClient', lambda **kw: SimpleNamespace(chat=chat))
    with pytest.raises(RuntimeError, match='invalid.*after three attempts|invalid JSON'):
        asyncio.run(critic.tier2_vlm_audit(cfg, p, shot, bible))
    assert chat.await_count == 3


def test_immediate_stop_releases_job_lock(tmp_path, monkeypatch):
    from veriframe import ui
    from veriframe.jobs import production_lease
    monkeypatch.chdir(tmp_path)
    async def run():
        async def forever():
            await asyncio.sleep(999)
        ui._launch_job('test:ep01', forever)
        with pytest.raises(Exception) as error:
            ui._launch_job('test:ep02', forever)
        assert error.value.status_code == 409
        await ui.stop_production('test', 'ep01')
        await asyncio.sleep(0)
        with production_lease():
            pass
    asyncio.run(run())


def test_failed_frame_never_animates(cfg, shot, bible, tmp_path, monkeypatch):
    import veriframe.production as production
    show = tmp_path/'show'; ep = show/'ep01'; ep.mkdir(parents=True)
    (show/'show_bible.json').write_text(bible.model_dump_json())
    (ep/'shot_list.json').write_text(ShotList(episode_id='ep01', shots=[shot]).model_dump_json())
    events = []
    class Pool:
        def __init__(self, *a, **kw): pass
        async def render_keyframe(self, s, path, seed):
            events.append('image'); path.write_bytes(b'candidate')
        async def animate_shot(self, *a, **kw):
            events.append('VIDEO')
    async def audio(sem, url, model, b, s, directory, db):
        from veriframe.stages.audio import _write_silent_wav
        p = directory/f'{s.shot_id}.wav'; _write_silent_wav(p, 1)
        db.set_shot_audio(s.shot_id, str(p), s.duration_sec)
    failed = CriticReport(passed=False, score=.4)
    async def repair(*a, **kw): return a[4][0], failed
    monkeypatch.setattr(production, 'ComfyWorkerPool', Pool)
    monkeypatch.setattr(production, '_synthesize_shot_audio', audio)
    monkeypatch.setattr(production, 'audit_frame', AsyncMock(return_value=failed))
    monkeypatch.setattr(production, 'recover_frame', repair)
    with pytest.raises(ValueError, match='needs review'):
        asyncio.run(production.render_episode(cfg, show, 'ep01', ['gpu0','gpu1'], '', mode='shot'))
    assert events == ['image', 'image']


def test_backend_uploads_to_selected_worker_and_serializes(cfg, tmp_path):
    import httpx
    from veriframe.backends import comfy
    events = []; active = 0; maximum = 0
    def handler(request):
        nonlocal active, maximum
        host = request.url.host
        if request.url.path == '/upload/image':
            events.append(('upload', host))
            return httpx.Response(200, json={'name': host+'.png'})
        if request.url.path == '/prompt':
            active += 1; maximum = max(maximum, active)
            graph = json.loads(request.content)['prompt']
            assert graph['image'] == host+'.png'
            events.append(('prompt', host))
            return httpx.Response(200, json={'prompt_id':'job'})
        if request.url.path == '/history/job':
            active -= 1
            return httpx.Response(200, json={'job': {'outputs': {'8': {'images': [{'filename':'x.png'}]}}}})
        if request.url.path == '/view': return httpx.Response(200, content=b'png')
        if request.url.path == '/free': return httpx.Response(200, json={})
        raise AssertionError(request.url)
    original = httpx.AsyncClient
    image = tmp_path/'input.png'; image.write_bytes(b'png')
    async def run():
        pool = comfy.ComfyWorkerPool(cfg, ['http://gpu0', 'http://gpu1'])
        await asyncio.gather(*[pool._run_graph({'image':'__IMAGE__'}, tmp_path/f'{i}.png',
            poll_interval=.001, local_images={'__IMAGE__':image}) for i in range(2)])
    with pytest.MonkeyPatch.context() as m:
        m.setattr(comfy.httpx, 'AsyncClient', lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
        asyncio.run(run())
    assert maximum == 1
    assert events == [('upload','gpu0'),('prompt','gpu0'),('upload','gpu1'),('prompt','gpu1')]


def test_mux_preserves_planned_duration(cfg, tmp_path):
    from veriframe.stages.audio import _write_silent_wav
    from veriframe.stages.editor import _run_ffmpeg, mux_single_shot, probe_duration
    async def run():
        raw = tmp_path/'raw.mp4'; audio = tmp_path/'audio.wav'; mux = tmp_path/'mux.mp4'
        _write_silent_wav(audio, 2)
        await _run_ffmpeg(['-f','lavfi','-i','color=c=blue:s=128x72:r=24:d=4',
                           '-c:v','libx264','-pix_fmt','yuv420p',str(raw)])
        await mux_single_shot(cfg, raw, audio, mux, 4)
        assert await probe_duration(mux) == pytest.approx(4, abs=.1)
        _write_silent_wav(audio, 5)
        with pytest.raises(ValueError, match='truncate'):
            await mux_single_shot(cfg, raw, audio, mux, 4)
    asyncio.run(run())


def test_preview_reuses_image_and_finishes_each_shot_before_next(cfg, shot, bible, tmp_path, monkeypatch):
    import veriframe.production as production
    from PIL import Image
    from veriframe.stages.audio import _write_silent_wav
    from veriframe.stages.editor import _run_ffmpeg
    cfg.render.width = 128; cfg.render.height = 72
    show = tmp_path/'show'; ep = show/'ep01'; ep.mkdir(parents=True)
    shot.duration_sec = 7.5
    second = shot.model_copy(update={'shot_id':'ep01_sc01_sh02', 'duration_sec':3,
                                    'continue_previous_shot':True})
    (show/'show_bible.json').write_text(bible.model_dump_json())
    (ep/'shot_list.json').write_text(ShotList(episode_id='ep01', shots=[shot, second]).model_dump_json())
    events = []
    class Pool:
        def __init__(self, *a, **kw): pass
        async def render_keyframe(self, s, path, seed):
            events.append(('image', s.shot_id)); Image.new('RGB',(128,72),'blue').save(path)
        async def render_conditioned_keyframe(self, s, ref, path, denoise, seed):
            assert Path(ref).exists()
            events.append(('conditioned', s.shot_id)); Image.new('RGB',(128,72),'blue').save(path)
        async def animate_shot(self, s, start, path):
            events.append(('animate', s.shot_id))
            await _run_ffmpeg(['-f','lavfi','-i',f'color=c=blue:s=128x72:r=24:d={s.duration_sec+.1}',
                               '-c:v','libx264','-pix_fmt','yuv420p',str(path)])
    async def audio(sem, url, model, b, s, directory, db):
        events.append(('audio', s.shot_id))
        path = directory/f'{s.shot_id}.wav'; _write_silent_wav(path, 1)
        db.set_shot_audio(s.shot_id, str(path), s.duration_sec)
    monkeypatch.setattr(production, 'ComfyWorkerPool', Pool)
    monkeypatch.setattr(production, '_synthesize_shot_audio', audio)
    monkeypatch.setattr(production, 'audit_frame', AsyncMock(return_value=CriticReport(passed=True, score=.95)))
    monkeypatch.setattr(production, 'detect_temporal_spike_frames', lambda path: [])
    async def run():
        await production.render_episode(cfg, show, 'ep01', None, '', mode='frame')
        assert [e[0] for e in events] == ['audio','image','image']
        events.clear()
        await asyncio.wait_for(production.render_episode(cfg, show, 'ep01', None, '', mode='scene'), timeout=10)
        assert events == [('audio',second.shot_id), ('animate',shot.shot_id),('animate',shot.shot_id),
                          ('conditioned',second.shot_id),('conditioned',second.shot_id),('animate',second.shot_id)]
        events.clear()
        await asyncio.wait_for(production.render_episode(cfg, show, 'ep01', None, '', mode='scene'), timeout=10)
        assert events == []
    asyncio.run(run())


def test_valid_flag_does_not_override_moderate_defect():
    from veriframe.schema import CriticDefect
    from veriframe.stages.critic import report_passes
    report = CriticReport(passed=True, score=.99, defects=[CriticDefect(
        defect_id='grid', defect_type='composition', scope='global', severity='moderate',
        bbox_2d=[0,0,64,64], description='grid', repair_prompt='single frame')])
    assert not report_passes(report, .85)


def test_animation_frame_counts_and_no_silent_cap(cfg, shot, monkeypatch):
    from veriframe.backends.comfy import ComfyWorkerPool
    pool = ComfyWorkerPool(cfg, ['http://gpu0'], workflows_dir=ROOT/'workflows')
    graphs = []
    async def capture(graph, *a, **kw): graphs.append(graph); return Path('clip.mp4')
    monkeypatch.setattr(pool, '_run_graph', capture)
    async def run():
        shot.duration_sec = 5.7
        await pool.animate_shot(shot, 'start.png', 'clip.mp4')
        assert (graphs[-1]['6']['inputs']['length'] - 1) % 8 == 0
        assert graphs[-1]['6']['inputs']['length'] / cfg.render.fps >= 5.7
        shot.render_tier = 'hero'
        await pool.animate_shot(shot, 'start.png', 'clip.mp4')
        assert (graphs[-1]['8']['inputs']['length'] - 1) % 4 == 0
        shot.duration_sec = 9
        with pytest.raises(ValueError, match='continuation segments'):
            await pool.animate_shot(shot, 'start.png', 'clip.mp4')
    asyncio.run(run())
