"""Restore verifiable Aurelia PEFT checkpoints. Only Python 3.11+ is required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = json.loads((ROOT / "training/adapter_release.json").read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def fetch(url, path, expected):
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / "download"
            with urlopen(url, timeout=120) as src, staged.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            verify(staged, expected)
            staged.replace(path)
    else:
        verify(path, expected)


def restore_base(root, check):
    base = RELEASE["base"]
    folder = root / base["path"]
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, sha in base["files"].items():
        if check:
            verify(folder / name, sha)
        else:
            url = f"https://huggingface.co/{base['repo']}/resolve/{base['revision']}/{name}"
            fetch(url, folder / name, sha)
    manifest = folder / "manifest.sha256"
    if not check and not manifest.exists():
        manifest.write_text("".join(f"{s}  {n}\n" for n, s in base["files"].items()),
                            encoding="utf-8", newline="\n")
    entries = {name: sha for sha, name in
               (line.split(None, 1) for line in manifest.read_text(encoding="utf-8").splitlines() if line)}
    if entries != base["files"]:
        raise ValueError(f"Check existing manifest: {manifest}")
    print("Verified", folder, flush=True)


def restore_adapter(root, item, check, offline):
    target = root / item["path"]
    if not check and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            archive = (offline or Path(tmp)) / item["asset"]
            if offline:
                verify(archive, item["sha256"])
            else:
                url = (f"https://github.com/{RELEASE['repository']}/releases/download/"
                       f"{RELEASE['tag']}/{item['asset']}")
                fetch(url, archive, item["sha256"])
            staged = Path(tmp) / "checkpoint"
            staged.mkdir()
            with zipfile.ZipFile(archive) as z:
                if sorted(z.namelist()) != sorted(item["files"]):
                    raise ValueError(f"Unexpected contents: {archive}")
                for name, sha in item["files"].items():
                    if Path(name).name != name:
                        raise ValueError(name)
                    with z.open(name) as src, (staged / name).open("wb") as out:
                        shutil.copyfileobj(src, out)
                    verify(staged / name, sha)
            staged.rename(target)
    else:
        for name, sha in item["files"].items():
            verify(target / name, sha)
    print("Verified", item["id"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=os.environ.get("AURELIA_DATA_ROOT", r"E:\曜金智投资料" if os.name == "nt" else str(Path.home() / "aurelia")))
    p.add_argument("--base", action="store_true", help="include the pinned Hugging Face base")
    p.add_argument("--check", action="store_true", help="verify installed files without downloading")
    p.add_argument("--archives", type=Path, help="local directory with downloaded adapter ZIP files")
    p.add_argument("--adapter", action="append", choices=[a["id"] for a in RELEASE["adapters"]])
    p.add_argument("--all", action="store_true", help="all adapters")
    args = p.parse_args()
    if not (args.base or args.adapter or args.all):
        for item in RELEASE["adapters"]:
            print(item["id"], item["path"])
        return
    if args.base:
        restore_base(args.root, args.check)
    for item in RELEASE["adapters"]:
        if args.all or item["id"] in (args.adapter or []):
            restore_adapter(args.root, item, args.check, args.archives)


if __name__ == "__main__":
    main()
