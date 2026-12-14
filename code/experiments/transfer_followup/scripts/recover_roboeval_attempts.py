"""Resume the test split from complete attempts left by a stopped RoboEval job."""

import argparse
import json
import os
from pathlib import Path
import shutil


def attempts(run):
    rows = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        tag = row["cont"]["tag"]
        if tag in rows:
            raise ValueError(f"Duplicate attempt {tag} in {run}")
        rows[tag] = row
    for directory in ("trace", "frames"):
        files = {path.stem for path in (run / directory).glob("*.npz")}
        if files != rows.keys():
            raise ValueError(f"Metadata and {directory} differ in {run}")
    return rows


def copy_existing(source, destination):
    if Path(source).name == "verified_holds.jsonl":
        return shutil.copy2(source, destination)
    return os.link(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "merge"))
    parser.add_argument("--family", required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = attempts(args.previous / "test")
    expected = {f"{args.family}_{seed}_r{attempt}"
                for seed in range(10000000, 10000010) for attempt in range(3)}
    if not prior.keys() <= expected:
        raise ValueError("Existing test attempt identifiers differ from the collection protocol")
    missing = expected - prior.keys()
    if args.phase == "plan":
        for split in ("train", "calibration", "test"):
            shutil.copytree(args.previous / split, args.output / split, copy_function=copy_existing)
        seeds = sorted({int(tag.split("_")[1]) for tag in missing})
        for seed in seeds:
            count = 1 if f"{args.family}_{seed}_r0" in missing and all(
                f"{args.family}_{seed}_r{repeat}" not in missing for repeat in (1, 2)
            ) else 3
            print(seed, count)
        return

    recovered = {}
    new_test = args.output / "test"
    for tag in sorted(missing):
        seed = tag.split("_")[1]
        run = args.output / "recovery" / seed
        recovered[tag] = attempts(run)[tag]
        for directory in ("trace", "frames"):
            os.link(run / directory / f"{tag}.npz", new_test / directory / f"{tag}.npz")
    temporary = new_test / "episodes.jsonl.part"
    temporary.write_text("".join(json.dumps(row) + "\n" for row in (prior | recovered).values()))
    temporary.replace(new_test / "episodes.jsonl")
    if attempts(new_test).keys() != expected:
        raise ValueError("Recovered test data does not contain all expected attempts")
    print(f"Retained {len(prior)} test attempts and recovered {len(recovered)}: {sorted(recovered)}")


if __name__ == "__main__":
    main()
