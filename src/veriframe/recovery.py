"""Bounded, disk-checkpointed image recovery. No DB approval side effects."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from PIL import Image
from veriframe.schema import CriticReport
from veriframe.stages.critic import audit_frame, build_feathered_mask, report_passes

VERSION = 1

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)

def valid_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, ValueError):
        return False

def rank(report, threshold):
    # Removing severe defects outranks a small increase in a subjective score.
    return (report_passes(report, threshold),
            -sum(d.severity == 'critical' for d in report.defects),
            -sum(d.severity == 'moderate' for d in report.defects), report.score)

def context_key(cfg, shot, bible):
    refs = {p: digest(p) for c in bible.characters for p in c.reference_images}
    workflows = {str(p): digest(p) for p in sorted(Path('workflows').glob('*.json'))}
    return hashlib.sha256(json.dumps({
        'version': VERSION, 'shot': shot.model_dump(), 'bible': bible.model_dump(),
        'cfg': cfg.model_dump(), 'refs': refs, 'workflows': workflows,
        'critic_code': digest(Path(__file__).parent/'stages/critic.py'),
    }, sort_keys=True).encode()).hexdigest()[:16]

async def recover_frame(cfg, pool, shot, bible, seeds, root, progress=print,
                        max_repairs=3, max_regenerations=2, threshold=0.90):
    """Seeds are existing candidates; every attempt is journaled before spending GPU time."""
    root = Path(root) / context_key(cfg, shot, bible)
    root.mkdir(parents=True, exist_ok=True)
    journal = root/'journal.json'
    state = json.loads(journal.read_text()) if journal.exists() else {'operations': []}
    threshold = max(threshold, cfg.render.pass_score_threshold)

    async def review(path):
        sha = digest(path)
        cache = root/f'qc_{sha}.json'
        if cache.exists():
            data = json.loads(cache.read_text())
            return CriticReport.model_validate(data['report'])
        progress(f'{shot.shot_id}: reviewing {path.name}')
        report = await audit_frame(cfg, path, shot, bible, check_palette=False)
        write_json(cache, {'image_sha256':sha,'report':report.model_dump()})
        return report

    candidates = []
    for path in map(Path, seeds):
        if valid_image(path):
            candidates.append((path, await review(path)))
    for operation in state['operations']:
        path = Path(operation['output'])
        if operation.get('sha') == (digest(path) if valid_image(path) else None) and operation.get('sha'):
            candidates.append((path, await review(path)))

    async def finish(path, report):
        write_json(root/'selected.json', {'path':str(path),'sha256':digest(path),
                    'report':report.model_dump(),'threshold':threshold})
        return path, report

    while True:
        best = max(candidates, key=lambda item:rank(item[1],threshold)) if candidates else None
        if best and report_passes(best[1], threshold):
            return await finish(*best)
        repairs = sum(o['kind']=='repair' for o in state['operations'])
        regenerations = sum(o['kind']=='regenerate' for o in state['operations'])
        local = [] if not best else [d for d in best[1].defects
                    if d.scope=='local' and d.severity in ('moderate','critical')]
        global_severe = best and any(d.scope=='global' and d.severity in ('moderate','critical')
                                    for d in best[1].defects)
        if local and not global_severe and repairs < max_repairs:
            kind = 'repair'
            defect = sorted(local,key=lambda d:d.severity!='critical')[0]
            mask = root/f'mask_{repairs+1}.png'
            build_feathered_mask(best[0],defect.bbox_2d,mask,pad_ratio=0.05)
            prompt = (shot.visual_prompt + '. EDIT ONLY THE MASKED REGION: ' + defect.repair_prompt
                      + '. Preserve all unmasked people, clothing and architecture.')
        elif regenerations < max_regenerations:
            kind = 'regenerate'
        else:
            write_json(root/'needs_review.json', {
                'reason':'Bounded image correction budget exhausted',
                'best_image':str(best[0]) if best else None,
                'report':best[1].model_dump() if best else None,
                'operations':state['operations'],
            })
            raise RuntimeError(f'{shot.shot_id}: correction budget exhausted. Review {root}/needs_review.json; rerunning does not reset the budget.')
        index = len(state['operations']) + 1
        output = root/f'attempt_{index}.png'
        operation = {'kind':kind,'output':str(output),'status':'started'}
        state['operations'].append(operation)
        write_json(journal,state)
        progress(f'{shot.shot_id}: automatic {kind} {index}')
        try:
            if kind=='repair':
                produced = await pool.inpaint_region(best[0],mask,prompt,0.6,1,root/f'repair_{index}')
                output.write_bytes(Path(produced).read_bytes())
            else:
                revised = shot.model_copy(deep=True)
                if best:
                    fixes = '; '.join(d.repair_prompt for d in best[1].defects if d.severity!='minor')
                    revised.visual_prompt += '. Correction priorities: ' + fixes
                await pool.render_keyframe(revised,output,seed=81000+index)
            if not valid_image(output):
                raise RuntimeError(f'Invalid generated image: {output}')
            operation.update(status='rendered',sha=digest(output))
            write_json(journal,state)
            report = await review(output)
            operation['status']='reviewed'
            operation['report']=report.model_dump()
            candidates.append((output,report))
            write_json(journal,state)
        except BaseException as exc:
            operation['error']=f'{type(exc).__name__}: {exc}'
            write_json(journal,state)
            raise
