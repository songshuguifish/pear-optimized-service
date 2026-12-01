"""Locate the pinned CFS service bundle and start both TP4 engines in one TI-ONE pod."""

import hashlib
import os
from pathlib import Path
import re


MANIFEST_SHA256 = "1bdd88e4a58ad7ed2ce1d1411f23b835318780c1e25c69c6b83e3d716da23c56"


def find_bundle(candidates):
    for root in candidates:
        manifest = root / "runtime.sha256"
        if manifest.is_file() and hashlib.sha256(manifest.read_bytes()).hexdigest() == MANIFEST_SHA256:
            return root
    raise SystemExit("Mount the PEAR service bundle with the pinned runtime.sha256 at the root of a volume.")


def main():
    candidates = [Path("/data/model"), Path("/data/volume"), Path("/opt/pear")]
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        mount = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), line.split()[4])
        candidates.append(Path(mount))
    bundle = find_bundle(candidates)
    os.environ["PEAR_RUNTIME_CACHE"] = "/tmp/pear-optimized-runtime"
    os.execvp("bash", ["bash", str(bundle / "serve.sh"), "--host", "0.0.0.0", "--port", "8000"])


if __name__ == "__main__":
    main()
