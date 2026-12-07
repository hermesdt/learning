"""Download a small sample of Nutrition5k: only the overhead rgb.png of each dish plus the cafe1 metadata CSV.

Do NOT download the full archive (181 GB). This script uses the public GCS bucket over HTTPS and the
standard library only, so it runs before installing dependencies.

    python download_data.py            # 150 dishes, seed 0 -> data/
    python download_data.py --n 90     # smaller run
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BUCKET = "nutrition5k_dataset"
PREFIX = "nutrition5k_dataset"
HTTPS = f"https://storage.googleapis.com/{BUCKET}/{PREFIX}"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def list_overhead_dishes() -> set[str]:
    """Dish ids that have an overhead RealSense capture (not every dish in the CSV has one)."""
    dishes, token = set(), None
    while True:
        params = {"prefix": f"{PREFIX}/imagery/realsense_overhead/", "delimiter": "/", "maxResults": "1000"}
        if token:
            params["pageToken"] = token
        page = json.loads(fetch(f"{LIST_API}?{urllib.parse.urlencode(params)}"))
        for prefix in page.get("prefixes", []):
            dishes.add(prefix.rstrip("/").rsplit("/", 1)[-1])
        token = page.get("nextPageToken")
        if not token:
            return dishes


def read_metadata(path: Path) -> dict[str, dict]:
    """dish_metadata_cafe1.csv has no header: dish_id, total kcal, mass, fat, carb, protein,
    then groups of 7 per ingredient (id, name, grams, kcal, fat, carb, protein)."""
    dishes = {}
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if len(row) < 6:
                continue
            ingredients = []
            for i in range(6, len(row) - 6, 7):
                ingredients.append({"name": row[i + 1], "grams": round(float(row[i + 2]), 1)})
            dishes[row[0]] = {
                "dish_id": row[0],
                "kcal": round(float(row[1]), 1),
                "mass_g": round(float(row[2]), 1),
                "ingredients": ingredients,
            }
    return dishes


def download_image(dish_id: str) -> str | None:
    out = DATA / "images" / f"{dish_id}.png"
    if not out.exists():
        try:
            body = fetch(f"{HTTPS}/imagery/realsense_overhead/{dish_id}/rgb.png")
        except Exception as exc:  # noqa: BLE001 - report and skip this dish
            print(f"  skip {dish_id}: {exc}")
            return None
        if not body.startswith(PNG_MAGIC):
            print(f"  skip {dish_id}: not a PNG")
            return None
        out.write_bytes(body)
    return str(out.relative_to(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=150, help="dishes to download (split in 3 equal parts)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    (DATA / "images").mkdir(parents=True, exist_ok=True)
    meta_path = DATA / "dish_metadata_cafe1.csv"
    if not meta_path.exists():
        print("Downloading metadata/dish_metadata_cafe1.csv ...")
        meta_path.write_bytes(fetch(f"{HTTPS}/metadata/dish_metadata_cafe1.csv"))
    metadata = read_metadata(meta_path)

    print("Listing dishes with an overhead photo ...")
    overhead = list_overhead_dishes()
    pool = sorted(d for d in overhead if d in metadata and metadata[d]["kcal"] > 0)
    print(f"  {len(overhead)} overhead captures, {len(pool)} also in cafe1 metadata with kcal > 0")

    order = random.Random(args.seed).sample(pool, len(pool))
    print(f"Downloading {args.n} images (~0.4 MB each) ...")
    dishes, start = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        while len(dishes) < args.n and start < len(order):
            batch = order[start : start + args.n - len(dishes)]  # only replace the ones that failed
            start += len(batch)
            for dish_id, path in zip(batch, ex.map(download_image, batch)):
                if path:
                    dishes.append(dict(metadata[dish_id], image=path))

    third = len(dishes) // 3
    splits = {
        "train": dishes[:third],
        "val": dishes[third : 2 * third],
        "test": dishes[2 * third : 3 * third],
        "meta": {"seed": args.seed, "n": len(dishes), "source": f"gs://{BUCKET}/{PREFIX}"},
    }
    (DATA / "splits.json").write_text(json.dumps(splits, indent=1))
    for name in ("train", "val", "test"):
        kcal = [d["kcal"] for d in splits[name]]
        print(f"  {name:5s}: {len(kcal):3d} dishes, mean {sum(kcal) / len(kcal):.0f} kcal")
    print("Wrote data/splits.json")


if __name__ == "__main__":
    main()
