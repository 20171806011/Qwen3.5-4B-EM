"""One-command Hugging Face Hub uploader for Qwen3.5-4B-EM release folders.

Usage:
  1. Login once:  hf auth login   (or set HF_TOKEN=hf_xxx)
  2. Upload v1.0: python upload_to_hf.py --repo-id <your-username>/Qwen3.5-4B-EM-v1.0 --folder hf_release_v1_0
  3. Upload v2.0-native-preview: python upload_to_hf.py --repo-id <your-username>/Qwen3.5-4B-EM-v2.0-native-preview --folder hf_release_v2_0_native_preview
  4. Upload v2.0 GA: python upload_to_hf.py --repo-id <your-username>/Qwen3.5-4B-EM-v2.0 --folder hf_release_v2_0_ga
  5. Upload v3.0 GA: python upload_to_hf.py --repo-id <your-username>/Qwen3.5-4B-EM-v3.0 --folder hf_release_v3_0_ga
"""
from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import HfApi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="Target Hugging Face repo id, e.g. zexu/Qwen3.5-4B-EM-v1.0")
    ap.add_argument("--folder", default="hf_release_v1_0", help="Release folder relative to project root")
    ap.add_argument("--private", action="store_true", help="Create as private repo")
    args = ap.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        folder = Path(__file__).resolve().parent / args.folder
    if not folder.is_dir():
        raise FileNotFoundError(f"Release folder not found: {folder}")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    url = api.upload_folder(
        folder_path=str(folder),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=f"Upload {folder.name}",
    )
    print(f"UPLOADED_OK: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
