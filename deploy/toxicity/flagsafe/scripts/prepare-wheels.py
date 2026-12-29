"""Fetch the exact Linux amd64 CPython 3.10 wheels, or verify a populated cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import urllib.request

BACKEND = Path(__file__).resolve().parent.parent / "backend"
CACHE = BACKEND / "wheels"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(item):
    name, version, digest = item
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=45) as res:
        release = json.load(res)
    wheel, = (f for f in release["urls"] if f["digests"]["sha256"] == digest)
    filename = wheel["filename"]
    if (filename != Path(filename).name or not filename.endswith(".whl")
            or not wheel["url"].startswith("https://files.pythonhosted.org/")):
        raise ValueError("Unexpected wheel metadata for " + name)
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        target = Path(temp) / filename
        with urllib.request.urlopen(wheel["url"], timeout=120) as src, target.open("wb") as out:
            shutil.copyfileobj(src, out)
        if sha256(target) != digest:
            raise ValueError("Incorrect digest for " + name)
        target.replace(CACHE / filename)
    print("Verified", filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Do not download missing files")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    expected = {}
    for line in (BACKEND / "requirements.lock").read_text().splitlines():
        item = re.fullmatch(r"([\w.-]+)==([\w.]+) --hash=sha256:([0-9a-f]{64})", line)
        if not item:
            raise SystemExit("Invalid requirements.lock")
        expected[item[3]] = item.groups()
    pinned = {f"{name}=={version}" for name, version, _ in expected.values()}
    direct = set((BACKEND / "requirements.txt").read_text().splitlines())
    # numpy is already provided by the pinned upstream PyTorch image.
    if direct - pinned - {"numpy==1.26.4"}:
        raise SystemExit("Update requirements.lock to match requirements.txt")
    pending = dict(expected)
    for path in CACHE.glob("*.whl"):
        if not pending.pop(sha256(path), None):
            raise SystemExit("Unexpected wheel, check cache: " + path.name)
    if args.check and pending:
        raise SystemExit("Missing wheels: " + ", ".join(row[0] for row in pending.values()))
    if pending:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(download, pending.values()))
    print(f"{len(expected)} pinned wheels verified")


if __name__ == "__main__":
    main()
