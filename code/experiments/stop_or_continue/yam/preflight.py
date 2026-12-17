"""Inventory the active Python environment and selected local OpenPI snapshots offline.

Never imports robot drivers, opens devices, loads checkpoints or executes train_config.py.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys


MANIFEST = Path(__file__).with_name("openpi_manifest.json")


def digest(file, spec):
    # HF uses Git object IDs for small files and raw SHA-256 for LFS objects.
    if "sha256" in spec:
        hasher = hashlib.sha256()
        expected = spec["sha256"]
    else:
        hasher = hashlib.sha1(f"blob {spec['bytes']}\0".encode())
        expected = spec["git_blob"]
    with file.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            hasher.update(part)
    return hasher.hexdigest() == expected


def inspect_snapshot(root, files, full=False):
    errors = {}
    for name, spec in files.items():
        path = root / name
        try:
            if not path.is_file():
                errors[name] = "missing"
            elif path.stat().st_size != spec["bytes"]:
                errors[name] = "wrong size"
            elif (full or "git_blob" in spec) and not digest(path, spec):
                errors[name] = "wrong digest"
        except OSError as exc:
            errors[name] = str(exc)
    return errors


def cached_snapshot(item):
    hf = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", hf / "hub")).expanduser()
    return hub / ("models--" + item["repo"].replace("/", "--")) / "snapshots" / item["revision"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cups", type=Path, help="Local OpenPI Cups snapshot root")
    parser.add_argument("--drawer", type=Path, help="Local OpenPI Drawer snapshot root")
    parser.add_argument("--full", action="store_true", help="Also hash all large parameter shards")
    args = parser.parse_args()
    inventory = json.loads(MANIFEST.read_text())
    print(f"Offline inventory only. {platform.system()} {platform.machine()} Python {platform.python_version()}")
    for name in ("openpi", "openpi_client", "jax", "torch", "lerobot", "i2rt", "cv2", "duckdb"):
        found = importlib.util.find_spec(name) is not None
        print(f"{name:15s}", "discoverable" if found else "not found in this interpreter")
    explicit_failure = False
    for task, item in inventory.items():
        explicit = getattr(args, task)
        root = explicit.expanduser() if explicit else cached_snapshot(item)
        print(f"{task}  {item['repo']} @ {item['revision']}  {root}")
        if not root.is_dir():
            print("  No snapshot at this path")
            explicit_failure |= explicit is not None
            continue
        errors = inspect_snapshot(root, item["files"], args.full)
        if errors:
            print(f"  {len(errors)} file mismatches")
            for path, issue in errors.items():
                print(f"  {path}   {issue}")
            explicit_failure |= explicit is not None
        else:
            print("  All file digests match" if args.full else
                  "  Sizes and Git digests match. Large shard contents unchecked")
    print("Not tested: policy loading, StayDone weights, data streams, camera mapping, timing or motion.")
    return int(explicit_failure)


if __name__ == "__main__":
    sys.exit(main())
