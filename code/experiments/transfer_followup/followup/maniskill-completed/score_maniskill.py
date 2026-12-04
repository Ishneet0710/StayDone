import json
from pathlib import Path
import time

import numpy as np
import torch
from robometer.data.dataset_types import ProgressSample, Trajectory
from robometer.evals.eval_server import compute_batch_outputs
from robometer.utils.save import load_model_from_hf
from robometer.utils.setup_utils import setup_batch_collator

root = Path.cwd()
exp, tokenizer, processor, model = load_model_from_hf(str(root / 'native'), torch.device('cuda'))
model.eval()
collate = setup_batch_collator(processor, tokenizer, exp, is_eval=True)
discrete = str(getattr(exp.loss, 'progress_loss_type', 'l2')).lower() == 'discrete'
bins = getattr(exp.loss, 'progress_discrete_bins', None) or getattr(exp.model, 'progress_discrete_bins', 10)
captured = []
model.success_head.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
scored = Path('features')
scored.mkdir(exist_ok=True)

@torch.inference_mode()
def score(path):
    with np.load(path, allow_pickle=False) as data:
        records = json.loads(str(data['records']))
        features = []
        for r, clip in zip(records, data['clips']):
            traj = Trajectory(frames=clip, frames_shape=tuple(clip.shape), task=r['instruction'], id=f'{path.stem}:{r["condition"]}', metadata={'subsequence_length':len(clip)}, video_embeddings=None)
            inputs = collate([ProgressSample(trajectory=traj, sample_type='progress')])['progress_inputs']
            inputs = {k: v.to('cuda') if hasattr(v,'to') else v for k,v in inputs.items()}
            captured.clear()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = compute_batch_outputs(model, tokenizer, inputs, 'progress', discrete, bins)
            values = np.asarray(out['outputs_success']['success_probs'], dtype=np.float32).reshape(-1)
            assert len(captured) == 1 and len(values) == len(clip)
            feature = captured[0].reshape(-1, captured[0].shape[-1])
            assert len(feature) == len(clip)
            r['baseline'] = float(values[-1])
            features.append(feature[-1].float().cpu().numpy())
    dest = scored / path.name
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f, records=json.dumps(records), features=np.stack(features))
    dest.with_suffix('.tmp').replace(dest)
    print('scored',path.stem,flush=True)

while True:
    paths = sorted(Path('clips').glob('*.npz'))
    for path in paths:
        if not (scored / path.name).exists():
            score(path)
    if (root/'collect.ok').exists() or (root/'collect.failed').exists():
        if len(paths) == len(list(Path('clips').glob('*.npz'))):
            break
    time.sleep(5)
