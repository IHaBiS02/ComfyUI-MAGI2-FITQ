#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Upload verified MAGI-2-preview FITQ 2.0 checkpoints to Hugging Face matching upstream Apache-2.0 license."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload MAGI-2 FITQ 2.0 folder to Hugging Face Hub.")
    ap.add_argument("--repo-id", required=True, help="Target HF repo id (e.g., IHaBiS/MAGI-2-preview-FITQ)")
    ap.add_argument("--folder", type=Path, required=True, help="Local folder to upload")
    ap.add_argument("--path-in-repo", default="", help="Optional subfolder path inside the HF repo")
    ap.add_argument("--commit-message", default="Upload verified FITQ 2.0 checkpoint")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    if args.path_in_repo:
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(args.folder),
            path_in_repo=args.path_in_repo,
            commit_message=args.commit_message,
            ignore_patterns=[".*.publish.lock", ".*.staging-*", ".*.backup-*", "__pycache__"],
        )
    else:
        api.upload_large_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(args.folder),
            ignore_patterns=[".*.publish.lock", ".*.staging-*", ".*.backup-*", "__pycache__"],
        )
    print(f"Successfully uploaded {args.folder} -> https://huggingface.co/{args.repo_id}/{args.path_in_repo}")


if __name__ == "__main__":
    main()
