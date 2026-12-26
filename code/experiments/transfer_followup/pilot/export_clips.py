"""Cut an eight-frame clip at every held stop, for scripts/score_robometer_clips.py. Needs no GPU.

Reads rollouts from collect.py or collect_dense.py. Frames come from the regular ten-step clock only, never from the
extra frames that collect.py saves when the simulator predicate changes. Outcomes go to labels.json, not to the clips.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from paired_stops import frame_indices


def clips_at(data, stops):
    import cv2

    offsets, jpeg, cache = data["jpeg_offsets"], data["jpeg"], {}

    def image(i):
        if i not in cache:
            decoded = cv2.imdecode(jpeg[offsets[i]:offsets[i + 1]], cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError(f"Unreadable camera frame {i}")
            cache[i] = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        return cache[i]

    return np.stack([np.stack([image(i) for i in frame_indices(data["frame_steps"], stop)]) for stop in stops])


def export(roots, output):
    (output / "clips").mkdir(parents=True)
    labels = {}
    for path in sorted(p for root in roots for p in root.glob("libero_*.npz")):
        if path.stem in labels:
            raise ValueError(f"Duplicate rollout {path.stem}")
        with np.load(path, allow_pickle=False) as data:
            meta, stops = json.loads(str(data["metadata"])), data["hold_steps"].astype(int).tolist()
            labels[path.stem] = dict(task=f"{meta['suite']}/{meta['task_id']:02d}", steps=stops,
                                     now=data["trace"][np.array(stops) - 1].astype(bool).tolist(),
                                     held=data["hold_traces"][:, -1].astype(bool).tolist())
            if "switch_task" in meta:
                labels[path.stem]["switch_task"] = meta["switch_task"]
            records = [dict(instruction=meta["instruction"], step=s, split=meta["split"]) for s in stops]
            np.savez_compressed(output / "clips" / path.name, records=json.dumps(records), clips=clips_at(data, stops))
    (output / "labels.json").write_text(json.dumps(labels) + "\n")
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.input, args.output)
    print(f"{len(result)} rollouts, {sum(len(r['steps']) for r in result.values())} clips")
