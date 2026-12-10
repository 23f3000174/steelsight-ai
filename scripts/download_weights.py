#!/usr/bin/env python
"""Fetch the trained checkpoints from the public Hugging Face Space.

The weights (~290 MB) live in the public Hugging Face model repository above, so a plain
``git clone`` of this GitHub repo does not carry them. Run this once before starting the app:

    python scripts/download_weights.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ID = "tayyab995/surfaceguard-weights"
FILES = ["ckpt_final/effb4.pt", "ckpt_final/mitb3.pt", "ckpt_final/scratch.pt"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(Path(__file__).resolve().parents[1] / "ckpt_final"))
    ap.add_argument("--repo", default=REPO_ID)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = dest / Path(name).name
        if target.exists():
            print(f"ok, already present: {target}")
            continue
        print(f"downloading {name} ...")
        path = hf_hub_download(repo_id=args.repo, repo_type="model", filename=name,
                               local_dir=str(dest.parent))
        print(f"  -> {path}")
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
