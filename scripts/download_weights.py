"""Fetch the released KCL MRI generators from the public dataset, with integrity checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.modelscope.cn/datasets/taiyigong3333/yixueyingxiang-benke/resolve/master/KCL-MRI/"


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest, name, digest):
    target = dest/name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if file_digest(target) != digest:
            raise ValueError(f"Preserving a conflicting local file: {target}")
    else:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                with urlopen(URL+name, timeout=120) as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        f.write(chunk)
                f.close()
                if file_digest(tmp) != digest:
                    raise ValueError(f"SHA-256 failed for {name}")
                os.link(tmp, target)
            finally:
                f.close()
                tmp.unlink(missing_ok=True)
    print("Verified",target,digest)


def main():
    index = json.loads((ROOT/'docs/models/checkpoints.json').read_text(encoding='utf-8'))
    files = {r['file']:r['sha256'] for r in index}
    opts = argparse.ArgumentParser(description=__doc__)
    which = opts.add_mutually_exclusive_group()
    which.add_argument('--file', choices=sorted(files),default='weights/t1-structural-e092.pth')
    which.add_argument('--all',action='store_true')
    opts.add_argument('--out',type=Path, default=ROOT/'artifacts/downloads')
    args = opts.parse_args()
    for name in files if args.all else [args.file]:
        if Path(name).is_absolute() or '..' in Path(name).parts or not name.startswith('weights/'):
            raise ValueError('Unexpected checkpoint path')
        download(args.out,name,files[name])


if __name__ == "__main__":
    main()
