#!/usr/bin/env python
"""Publish this project as a Hugging Face **Docker** Space.

The Space repository is assembled in a temporary directory so that it contains only what
the container needs (no notebooks, no git history, no reports), then uploaded with
``huggingface_hub`` which transparently stores the large ``.pt`` checkpoints with LFS.

Usage
-----
    export HF_TOKEN=hf_xxx            # a *write* token from https://huggingface.co/settings/tokens
    python scripts/deploy_space.py              # create the Space if needed, upload, make it public
    python scripts/deploy_space.py --dry-run    # only show what would be uploaded

Environment
-----------
    HF_REPO   repo id of the Space (default: tayyab995/surfaceguard)
    SG_THREADS torch threads inside the Space (default: 4, set in the Dockerfile as well)
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = os.environ.get("HF_REPO", "tayyab995/surfaceguard")

INCLUDE_FILES = ["app.py", "Dockerfile", "requirements.txt"]
INCLUDE_DIRS = ["surfaceguard", "assets", "docs", ".streamlit"]
# only the checkpoints the app can use (mitb3_trainonly.pt is the calibration copy, not needed here)
WEIGHTS = ["effb4.pt", "mitb3.pt", "scratch.pt"]
SKIP_PATTERNS = {"__pycache__", ".ipynb_checkpoints", "*.pyc"}
GITATTRIBUTES = """\
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
"""


def build(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for name in INCLUDE_FILES:
        shutil.copy2(src / name, dst / name)
    for name in INCLUDE_DIRS:
        if (src / name).exists():
            shutil.copytree(
                src / name,
                dst / name,
                ignore=shutil.ignore_patterns(*SKIP_PATTERNS),
            )
    (dst / "ckpt_final").mkdir(exist_ok=True)
    for name in WEIGHTS:
        shutil.copy2(src / "ckpt_final" / name, dst / "ckpt_final" / name)
    # the Space card lives at README.md inside the Space repository
    shutil.copy2(src / "HF_README.md", dst / "README.md")
    (dst / ".gitattributes").write_text(GITATTRIBUTES)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--private", action="store_true", help="keep the Space private")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        stage = build(ROOT, Path(tmp) / "space")
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        total = sum(p.stat().st_size for p in files)
        print(f"staging {len(files)} files ({total / 1e6:.1f} MB) -> {args.repo}")
        for p in files[:12]:
            print(f"  {p.relative_to(stage)}  ({p.stat().st_size / 1e6:.1f} MB)")
        if len(files) > 12:
            print(f"  ... and {len(files) - 12} more")
        if args.dry_run:
            return 0

        token = os.environ.get("HF_TOKEN")
        if not token:
            print("HF_TOKEN is not set (write token required)", file=sys.stderr)
            return 2

        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(args.repo, repo_type="space", space_sdk="docker", exist_ok=True,
                        private=args.private)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=args.repo,
            repo_type="space",
            commit_message="Deploy SurfaceGuard AI (EfficientNet-B4 + MiT-B3 ensemble)",
        )
        print(f"done -> https://huggingface.co/spaces/{args.repo}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
