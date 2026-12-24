"""Small public Vesuvius S3 reads. No credentials or cloud account needed."""

import time, threading, json, itertools
import hashlib
import tifffile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
CACHE = Path("data")
LOCAL = threading.local()


def get(key="", params=None):
    if not hasattr(LOCAL, "client"):
        client = requests.Session()
        client.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4,
                    backoff_factor=1,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
        LOCAL.client = client
    r = LOCAL.client.get(HOST + key, params=params, timeout=(12, 45))
    r.raise_for_status()
    return r.content


def cached(key):
    if ".." in key or key.startswith("/"):
        raise ValueError(key)
    f = CACHE / "s3" / key
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        b = get(key)
        tmp = f.with_name(f.name + ".part")
        tmp.write_bytes(b)
        tmp.replace(f)
    return f


VOLS = {
    139: "20250728140407-9.362um-1.2m-113keV",
    1447: "20250521151220-8.640um-1.2m-116keV",
}
SEGS = {139: "20260325000000-w046_20260325", 1447: "20260928183143-w058"}
CENTERS = {
    "cross": (139, (3808, 2389, 4149)),
    "gap": (1447, (4656, 3713, 13626)),
    "test": (139, (3810, 2558, 7390)),
    "bend": (139, (4409, 3545, 3545)),
}


# (scroll, row, column, radius in mesh nodes). Labels are for evaluation only.
CASES = {
    "cross": (139, 74, 68, 6),
    "gap": (1447, 164, 275, 6),
    "test": (139, 253, 64, 5),
    "bend": (139, 55, 142, 5),
    "plain": (1447, 161, 62, 6),
    "inner": (139, 112, 72, 6),
}


def paths(n):
    base = f"PHerc{n:04}/"
    vol = VOLS[n][:14]
    ct = base + "volumes/" + VOLS[n] + "-masked.zarr/0/"
    pred = (
        base
        + "representations/predictions/surfaces/"
        + vol
        + "-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/"
    )
    mesh = (
        base
        + "segments/"
        + SEGS[n]
        + "/mesh/"
        + SEGS[n][:14]
        + "-on-"
        + vol
        + ("-9.362um-t2" if n == 139 else "-8.64um")
        + ".tifxyz/"
    )
    return ct, pred, mesh


def readmesh(p):
    return np.stack([tifffile.imread(p / (k + ".tif")) for k in "xyz"], -1)


def keys_for(case):
    n, i, j, r = CASES[case]
    ct, pred, m = paths(n)
    keys = [m + f for f in ("meta.json", "x.tif", "y.tif", "z.tif")]
    for k in keys:
        cached(k)
    patch = readmesh(CACHE / "s3" / m)[i - r : i + r + 1, j - r : j + r + 1]
    if not (patch >= 0).all():
        raise ValueError("missing mesh points")
    # Read a pad for columns along a common ray, in both directions.
    v = np.cross(patch[-1, r] - patch[0, r], patch[r, -1] - patch[r, 0])
    pad = abs(v / np.linalg.norm(v)) * 62 + 4
    lo = np.floor((patch.min(axis=(0, 1)) - pad)[::-1]).astype(int)
    hi = np.ceil((patch.max(axis=(0, 1)) + pad)[::-1]).astype(int) + 1
    for group in (ct, pred):
        meta = group + ".zarray"
        keys.append(meta)
        a = json.loads(cached(meta).read_bytes())
        assert (
            a["zarr_format"] == 2
            and a["order"] == "C"
            and not a.get("filters")
            and a["dimension_separator"] == "/"
        )
        cs = np.array(a["chunks"])
        for idx in itertools.product(
            *(range(l, h + 1) for l, h in zip(lo // cs, (hi - 1) // cs))
        ):
            keys.append(group + "/".join(map(str, idx)))
    return keys, lo, hi


def fetch(cases):
    required = set()
    for case in cases:
        keys, lo, hi = keys_for(case)
        print(case, lo, hi, len(keys), flush=True)
        required.update(keys)
    todo = sorted(required, key=lambda k: ("volumes/" in k, k))

    def one(key):
        for attempt in range(3):
            try:
                fp = cached(key)
                return key, hashlib.sha256(fp.read_bytes()).hexdigest()
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = {}
        for count, (key, sha) in enumerate(pool.map(one, todo), 1):
            hashes[key] = sha
            if count % 10 == 0:
                print(count, "/", len(todo), flush=True)
    (CACHE / "checksums.json").write_text(json.dumps(hashes, indent=2, sort_keys=True))
    print(
        len(required),
        "files,",
        sum((CACHE / "s3" / k).stat().st_size for k in required) // 1024,
        "KiB",
    )


if __name__ == "__main__":
    import sys

    fetch(sys.argv[1:] or CASES)
