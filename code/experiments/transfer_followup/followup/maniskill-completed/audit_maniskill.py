from collections import Counter
import json
from pathlib import Path
import numpy as np
stats = Counter()
for f in sorted(Path('clips').glob('*.npz')):
    with np.load(f, allow_pickle=False) as batch:
        rows = json.loads(str(batch['records'])); frames = batch['clips']
    assert len(rows) == len(frames) and len(rows) in (2,3)
    assert frames.shape[1:] == (8,256,256,3)
    task=rows[0]['task']
    stats[task,'seeds'] += 1
    for row in rows:
        stats[task,row['condition'],row['success']] += 1
        if row.get('after_hold') is not None:
            stats[task,row['condition'],'after_hold',row['after_hold']] += 1
    if len(rows)==3:
        assert np.array_equal(frames[1,:6],frames[2,:6])
        assert not np.array_equal(frames[1,6:],frames[2,6:])
        stats[task,'verified_undo'] += rows[1]['success'] and not rows[2]['success']
result={'counts':[[list(key),v] for key,v in sorted(stats.items(),key=str)],'pre_intervention_frames_identical':True}
Path('maniskill_label_audit.json').write_text(json.dumps(result,indent=2)+'\n')
for key,v in stats.items():
    if key[-1] in ('seeds','verified_undo'):
        print(*key,v)
