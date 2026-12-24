"""Optional external cross-check only. These meshes never enter the repair code."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests, json, hashlib

BASE = "AndreasHad04/pherc139-unrolled"
DST = Path("data/turns")


def download(k):
    t = DST / k
    if not t.exists():
        r = requests.get(
            f"https://raw.githubusercontent.com/{BASE}/{rev}/turns/{k}", timeout=60
        )
        r.raise_for_status()
        assert len(r.content) < 30000000 and not r.content.startswith(
            b"version https://git-lfs"
        )
        t.parent.mkdir(exist_ok=True, parents=True)
        t.write_bytes(r.content)
    print(k, t.stat().st_size, flush=True)
    return k, hashlib.sha256(t.read_bytes()).hexdigest()


if __name__ == "__main__":
    DST.mkdir(parents=True, exist_ok=True)
    rev = "4474a2ef239bfb6dd4ae689ea37e5498a93306d0"
    with ThreadPoolExecutor(5) as pool:
        items = [
            f"PHerc0139_t{n:03}/" + k
            for n in (42, 43, 41, 44)
            for k in ("meta.json", "x.tif", "y.tif", "z.tif")
        ]
        hashes = dict(pool.map(download, items))
        (DST / "checksums.json").write_text(json.dumps(hashes, indent=2))
