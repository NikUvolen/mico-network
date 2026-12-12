"""Fresh Python process, no network connections, byte comparison against archived P6."""

import hashlib
import runpy
import sys
import tempfile
from pathlib import Path


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise RuntimeError(f"Network disabled: {event}")


def generate(stage, destination):
    script = Path(__file__).resolve().parents[1] / "run_p6.py"
    sys.argv = [str(script), stage, str(destination)]
    runpy.run_path(str(script), run_name="__main__")


def hashes(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


if __name__ == "__main__":
    sys.addaudithook(offline)
    with tempfile.TemporaryDirectory(prefix="p6-replay-") as tmp:
        for stage, name in (("prepare", "design"), ("run", "results")):
            folder = Path(tmp) / name
            generate(stage, folder)
            expected = hashes(Path(__file__).resolve().parents[2] / "outputs/p6" / name)
            if hashes(folder) != expected:
                raise SystemExit(f"Mismatch in {name}")
            for file, digest in expected.items():
                print(digest, f" {name}/{file}")
