"""Explicit file-backed scene sound cues. Missing assets never silently disappear."""
from __future__ import annotations
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from veriframe.stages.editor import _run_ffmpeg, probe_duration

class SoundCue(BaseModel):
    model_config = ConfigDict(extra='forbid')
    cue_id: str
    role: Literal['dialogue','ambience','effect','music']
    description: str
    asset: str
    provenance: str  # e.g. original synthesized rain, generated voice, licensed recording
    start_sec: float = Field(default=0,ge=0)
    duration_sec: float = Field(gt=0)
    gain_db: float = Field(default=0,ge=-60,le=12)
    loop: bool = False
    fade_sec: float = Field(default=0.05,ge=0)

class SceneSoundPlan(BaseModel):
    model_config = ConfigDict(extra='forbid')
    scene_id: str
    duration_sec: float = Field(gt=0)
    cues: list[SoundCue]
    @model_validator(mode='after')
    def valid_timeline(self):
        if len({c.cue_id for c in self.cues}) != len(self.cues):
            raise ValueError('Duplicate sound cue IDs')
        for c in self.cues:
            if c.start_sec+c.duration_sec > self.duration_sec+0.02:
                raise ValueError(f'{c.cue_id} extends beyond scene')
            if c.role=='dialogue' and c.loop:
                raise ValueError('Dialogue cannot loop')
            if c.fade_sec*2>c.duration_sec:
                raise ValueError('Fade exceeds cue length')
        return self

async def mix_scene(video: Path, plan: SceneSoundPlan, output: Path):
    if abs(await probe_duration(video)-plan.duration_sec)>0.1:
        raise ValueError('Sound plan does not match edited video duration')
    args=['-i',str(video)]
    filters=[]
    tracks=[]
    for i,cue in enumerate(plan.cues,1):
        path=Path(cue.asset)
        if not path.is_file(): raise FileNotFoundError(f'{cue.cue_id}: missing {path}')
        length=await probe_duration(path)
        if not cue.loop and length+0.05<cue.duration_sec:
            raise ValueError(f'{cue.cue_id}: source is shorter than the cue')
        if cue.role=='dialogue' and length>cue.duration_sec+0.05:
            raise ValueError(f'{cue.cue_id}: refusing to truncate dialogue')
        if cue.loop: args+=['-stream_loop','-1']
        args+=['-i',str(path)]
        normalize='loudnorm=I=-18:TP=-2:LRA=7,' if cue.role=='dialogue' else ''
        fade=f',afade=t=in:d={cue.fade_sec},afade=t=out:st={cue.duration_sec-cue.fade_sec}:d={cue.fade_sec}' if cue.fade_sec else ''
        filters.append(f'[{i}:a]atrim=duration={cue.duration_sec},asetpts=PTS-STARTPTS,'
                       f'{normalize}volume={cue.gain_db}dB{fade},adelay={round(cue.start_sec*1000)}:all=1,apad[t{i}]')
        tracks.append((cue.role,f'[t{i}]'))
    if not tracks: raise ValueError('No sound cues')
    voice=[label for role,label in tracks if role=='dialogue']
    bed=[label for role,label in tracks if role!='dialogue']
    if voice and bed:
        filters.append(''.join(voice)+f'amix=inputs={len(voice)}:normalize=0,asplit=2[v][key]')
        filters.append(''.join(bed)+f'amix=inputs={len(bed)}:normalize=0[b]')
        filters.append('[b][key]sidechaincompress=threshold=0.025:ratio=3:attack=20:release=300[duck]')
        filters.append('[v][duck]amix=inputs=2:normalize=0,alimiter=limit=0.89:level=false[a]')
    else:
        filters.append(''.join(label for _,label in tracks)+f'amix=inputs={len(tracks)}:normalize=0,alimiter=limit=0.89:level=false[a]')
    temporary=output.with_name(output.stem+'.partial.mp4')
    await _run_ffmpeg(args+['-filter_complex',';'.join(filters),'-map','0:v:0','-map','[a]',
        '-t',str(plan.duration_sec),'-c:v','copy','-c:a','aac','-b:a','192k','-ar','48000','-ac','2',
        '-movflags','+faststart',str(temporary)])
    if abs(await probe_duration(temporary)-plan.duration_sec)>0.1:
        raise ValueError('Mixed output duration mismatch')
    temporary.replace(output)
    return output
