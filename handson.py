"""Small helpers shared by the notebooks: paths, dataset download, pose loading."""

import hashlib
import json
import os
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("KPMS_DATA", ROOT / "data"))
PROJECTS = Path(os.environ.get("KPMS_PROJECTS", ROOT / "projects"))
CHUNKS = DATA / "by_chunks"
PUBLISHED = DATA / "published_labels"

BUCKET = (
    "https://data-proxy.ebrains.eu/api/v1/buckets/"
    "d-07cc3f2e-a924-4054-afa2-c3ca85c6f195"
)

BODYPARTS = [
    "snout", "earBaseR", "earBaseL", "neck", "forePawR", "forePawL",
    "middleSpine", "tailBase", "tailMiddle", "tailTip", "hindPawR", "hindPawL",
]
# the ten keypoints of the published run
USE_BODYPARTS = [b for b in BODYPARTS if b not in ("tailMiddle", "tailTip")]
SKELETON = [  # as in the published run; used for drawing only
    ["tailBase", "middleSpine"], ["tailBase", "hindPawR"], ["tailBase", "hindPawL"],
    ["middleSpine", "neck"], ["neck", "forePawR"], ["neck", "forePawL"],
    ["neck", "snout"], ["neck", "earBaseL"], ["neck", "earBaseR"],
    ["snout", "earBaseL"], ["snout", "earBaseR"],
]
FPS = 30

# trust the system's certificates and certifi's, as some systems give Python none
_SSL = ssl.create_default_context()
_SSL.load_verify_locations(certifi.where())


def list_remote(folder):
    """Files of one dataset folder, as {name, bytes, hash} dictionaries."""
    with urllib.request.urlopen(f"{BUCKET}?prefix={folder}&limit=5000", timeout=60, context=_SSL) as r:
        return json.load(r)["objects"]


def _is_complete(path, obj):
    if not path.exists() or path.stat().st_size != obj["bytes"]:
        return False
    if "-" in obj["hash"]:  # multipart upload: the hash is not a plain md5
        return True
    return hashlib.md5(path.read_bytes()).hexdigest() == obj["hash"]


def _download(obj, path, tries=4):
    for attempt in range(tries):
        if _is_complete(path, obj):
            return path
        try:
            with urllib.request.urlopen(f"{BUCKET}/{obj['name']}", timeout=120, context=_SSL) as r:
                path.write_bytes(r.read())
        except OSError:
            if attempt == tries - 1:
                raise
    if not _is_complete(path, obj):
        raise OSError(f"{path.name}: size or checksum does not match after {tries} tries")
    return path


def _progress_bar(objects, description):
    """Progress bar counting the bytes of the files that are done."""
    total = sum(obj["bytes"] for obj in objects)
    return tqdm(total=total, desc=description, unit="B", unit_scale=True, ncols=80)


def download_chunks(workers=8):
    """Download `data/3D_pose/by_chunks` (866 MB) to `CHUNKS`, with a progress bar.

    Files already there and complete are only checked.
    """
    CHUNKS.mkdir(parents=True, exist_ok=True)
    objects = list_remote("data/3D_pose/by_chunks/")
    paths = []
    with ThreadPoolExecutor(workers) as pool, _progress_bar(objects, "Pose files") as bar:
        jobs = {pool.submit(_download, o, CHUNKS / Path(o["name"]).name): o for o in objects}
        for job in as_completed(jobs):
            paths.append(job.result())
            bar.update(jobs[job]["bytes"])
    return sorted(paths)


def load_published_labels():
    """Published KpMS 0.5.2 output, one row per frame, without the marginals.

    The source files total 2.7 GB. Each is reduced to the columns used here,
    saved in `data/published_labels`, then deleted.
    """
    PUBLISHED.mkdir(parents=True, exist_ok=True)
    keep = ["counter", "session", "block", "chunk", "fnum"]
    keep += [f"syllable_run_{i}" for i in range(1, 7)] + ["heading"]
    keep += [f"latent_state_{i}" for i in range(8)]
    tables = []
    objects = list_remote("data/3D_pose/by_blocks_with_kpMS_labels/")
    bar = _progress_bar(objects, "Published labels")
    for obj in objects:
        slim = PUBLISHED / Path(obj["name"]).name.replace(".csv", ".csv.gz")
        if not slim.exists():
            full = _download(obj, PUBLISHED / Path(obj["name"]).name)
            partial = slim.with_suffix(".tmp")
            pd.read_csv(full, usecols=keep).to_csv(partial, index=False, compression="gzip")
            partial.rename(slim)
            full.unlink()
        tables.append(pd.read_csv(slim))
        bar.update(obj["bytes"])
    bar.close()
    df = pd.concat(tables, ignore_index=True)
    df["recording"] = df.session + "-" + df.block + "-" + df.chunk.map("{:06d}".format)
    return df


def clean_pose(coordinates, confidences, scale=1000.0, min_conf=0.6):
    """Convert metres to `scale` units and set low-confidence keypoints to NaN.

    In this dataset, scores below 0.6 are already stored as NaN while the
    coordinates next to them are kept, so NaN scores count as low confidence.
    KpMS interpolates the resulting NaN coordinates in `format_data`.
    """
    coords, confs = {}, {}
    for name in coordinates:
        xyz = coordinates[name] * scale
        conf = confidences[name]
        low = ~(conf >= min_conf)  # True for NaN as well
        xyz[low] = np.nan
        coords[name] = xyz
        confs[name] = np.clip(np.where(low, 0.0, conf), 0.0, 1.0)
    return coords, confs


def select_recordings(names, per_rat=None):
    """All recordings, or the first `per_rat` full-length ones for each rat."""
    names = sorted(names)
    if per_rat is None:
        return names
    picked = {}
    for name in names:
        picked.setdefault(name.split("-")[1], []).append(name)
    return [n for group in picked.values() for n in group[:per_rat]]


def run_durations(labels, fps=FPS):
    """Syllable durations in seconds; `labels` maps recording to label array."""
    out = []
    for z in labels.values():
        z = np.asarray(z)
        edges = np.flatnonzero(np.diff(z)) + 1
        out.append(np.diff(np.r_[0, edges, len(z)]))
    return np.concatenate(out) / fps
