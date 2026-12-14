"""Download YOLO26 checkpoints from the Ultralytics/YOLO26 Hugging Face repo."""
import argparse
import os

from huggingface_hub import hf_hub_download, list_repo_files

REPO = "Ultralytics/YOLO26"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="only list repo files")
    ap.add_argument("--file", action="append", default=[], help="file(s) to download")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "models"))
    args = ap.parse_args()

    files = list_repo_files(REPO)
    if args.list or not args.file:
        for f in files:
            print(f)
        return
    os.makedirs(args.out, exist_ok=True)
    for name in args.file:
        path = hf_hub_download(REPO, name, local_dir=args.out)
        print(path, os.path.getsize(path))


if __name__ == "__main__":
    main()
