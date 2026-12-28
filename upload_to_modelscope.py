"""One-command Alibaba ModelScope (魔搭社区) uploader for Qwen3.5-4B-EM release folders.

Direct mainland China access (no VPN required!).

Usage:
  1. Get your SDK Access Token from: https://modelscope.cn/my/myaccesstoken
  2. Run:
     python upload_to_modelscope.py --token <MODELSCOPE_TOKEN> --repo-id <your-id>/Qwen3.5-4B-EM-v1.0 --folder hf_release_v1_0
     python upload_to_modelscope.py --token <MODELSCOPE_TOKEN> --repo-id <your-id>/Qwen3.5-4B-EM-v2.0-native-preview --folder hf_release_v2_0_native_preview
     python upload_to_modelscope.py --token <MODELSCOPE_TOKEN> --repo-id <your-id>/Qwen3.5-4B-EM-v2.0 --folder hf_release_v2_0_ga
     python upload_to_modelscope.py --token <MODELSCOPE_TOKEN> --repo-id <your-id>/Qwen3.5-4B-EM-v3.0 --folder hf_release_v3_0_ga
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="Target ModelScope repo id, e.g. zexu/Qwen3.5-4B-EM-v1.0")
    ap.add_argument("--folder", default="hf_release_v1_0", help="Release folder relative to project root")
    ap.add_argument("--token", default=os.environ.get("MODELSCOPE_API_TOKEN", ""), help="ModelScope SDK token")
    ap.add_argument("--private", action="store_true", help="Create as private model repo (default: public)")
    ap.add_argument("--chinese-name", default="", help="Optional Chinese display name on ModelScope")
    args = ap.parse_args()

    if not args.token:
        raise SystemExit("Please pass --token <MODELSCOPE_TOKEN> or set MODELSCOPE_API_TOKEN (get from https://modelscope.cn/my/myaccesstoken)")

    folder = Path(args.folder)
    if not folder.is_dir():
        folder = Path(__file__).resolve().parent / args.folder
    if not folder.is_dir():
        raise FileNotFoundError(f"Release folder not found: {folder}")

    from modelscope.hub.api import HubApi
    from modelscope.hub.constants import Licenses, ModelVisibility

    api = HubApi()
    api.login(args.token)
    vis = ModelVisibility.PRIVATE if args.private else ModelVisibility.PUBLIC
    cn_name = args.chinese_name or f"Qwen3.5-4B-EM 电磁基带信号感知大模型 ({folder.name})"

    try:
        api.create_model(
            model_id=args.repo_id,
            visibility=vis,
            license=Licenses.APACHE_V2,
            chinese_name=cn_name,
        )
        print(f"CREATED_MODELSCOPE_REPO: https://modelscope.cn/models/{args.repo_id}", flush=True)
    except Exception as exc:
        print(f"CREATE_REPO_NOTE (may already exist): {exc}", flush=True)

    ms_cache = folder / ".ms_upload_cache"
    if ms_cache.exists():
        shutil.rmtree(ms_cache)
    try:
        api.upload_folder(
            repo_id=args.repo_id,
            folder_path=str(folder),
            commit_message=f"Upload {folder.name}",
            ignore_patterns=[".ms_upload_cache", ".ms_upload_cache/*", "**/__pycache__/*"],
        )
    except TypeError:
        api.upload_folder(
            repo_id=args.repo_id,
            folder_path=str(folder),
            commit_message=f"Upload {folder.name}",
        )
    finally:
        if ms_cache.exists():
            shutil.rmtree(ms_cache)
    print(f"UPLOADED_MODELSCOPE_OK: https://modelscope.cn/models/{args.repo_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
