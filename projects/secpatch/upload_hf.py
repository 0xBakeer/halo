"""Upload verified SecPatch dataset splits or merged checkpoints to HuggingFace Hub (private by default)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from huggingface_hub import HfApi

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload SecPatch dataset or checkpoint to HuggingFace Hub.")
    parser.add_argument("--repo-id", required=True, help="Target HF repo ID (e.g. 0xBakeer/secpatch-agent-dataset).")
    parser.add_argument("--repo-type", choices=("dataset", "model"), required=True)
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--allow-patterns", default=None, help="Optional comma-separated allow patterns.")
    parser.add_argument(
        "--ignore-patterns", default="verified_cache.jsonl,*.tmp", help="Comma-separated ignore patterns."
    )
    parser.add_argument("--public", action="store_true", help="Create as public (default: private).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type=args.repo_type, private=not args.public, exist_ok=True)
    allow = [p.strip() for p in args.allow_patterns.split(",") if p.strip()] if args.allow_patterns else None
    ignore = [p.strip() for p in args.ignore_patterns.split(",") if p.strip()] if args.ignore_patterns else None
    api.upload_folder(
        folder_path=str(args.local_dir),
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        allow_patterns=allow,
        ignore_patterns=ignore,
    )
    logger.info(
        "[upload_hf] uploaded %s -> %s (%s, private=%s)", args.local_dir, args.repo_id, args.repo_type, not args.public
    )


if __name__ == "__main__":
    main()
