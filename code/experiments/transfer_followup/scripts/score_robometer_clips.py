"""Score pre-extracted causal clips with the existing frozen Robometer scorer."""

import argparse
import json
from pathlib import Path

import numpy as np

from score import Scorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = sorted(args.input.glob("*.npz"))
    if not sources:
        raise RuntimeError(f"No labeled clips in {args.input}")
    scorer = Scorer(args.checkpoint)
    for source in sources:
        target = args.output / source.name
        if target.exists():
            continue
        with np.load(source, allow_pickle=False) as data:
            records = json.loads(str(data["records"]))
            features = []
            for record, clip in zip(records, data["clips"], strict=True):
                identifier = f"{source.stem}:{record['step']}"
                score, feature = scorer(clip, record["instruction"], identifier)
                record["baseline"] = score
                features.append(feature)
        temporary = target.with_suffix(".npz.part")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, records=json.dumps(records), features=np.stack(features))
        temporary.replace(target)
        print(f"Scored {len(records)} fixed stops for {source.stem}", flush=True)


if __name__ == "__main__":
    main()
