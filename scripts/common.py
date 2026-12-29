"""Code shared by `run_model.py` and `kappa_scan.py`.

The steps and the settings are those of notebooks 1 to 3.
"""

import json
import logging
import os
import sys
import traceback
import warnings
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures go to files: no window is needed
warnings.filterwarnings("ignore", message=".*non-interactive.*")

import h5py
import jax
import keypoint_moseq as kpms
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import handson as ho
import notify

plt.rcParams["figure.max_open_warning"] = 0

PROJECT = ho.PROJECTS / "rats3d"
PROJECT_DIR = str(PROJECT)
PER_RAT = {"quick": 4, "full": None}  # chunks per rat; None means all
KAPPA_RATIO = 10  # kappa is divided by this for the full model

log = logging.getLogger("kpms")


def config():
    return kpms.load_config(PROJECT_DIR)


# --- Running unattended: log file and email ---


@contextmanager
def unattended(title, email):
    """Log to `projects/logs`, and send an email when the work succeeds or fails.

    Yields a list: the lines added to it go into the email.
    """
    if email:
        notify.check()  # find a wrong password now, not in several hours
    folder = ho.PROJECTS / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{title.replace(' ', '_')}_{datetime.now():%Y-%m-%d_%H-%M-%S}.log"
    logging.basicConfig(
        level=logging.WARNING,
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")],
    )
    log.setLevel(logging.INFO)
    log.info("Starting %s on %s", title, ", ".join(str(d) for d in jax.devices()))
    log.info("Log file: %s", path)

    start = datetime.now()
    elapsed = lambda: timedelta(seconds=round((datetime.now() - start).total_seconds()))
    summary = []
    try:
        yield summary
    except (Exception, KeyboardInterrupt) as error:
        log.error("%s FAILED after %s\n%s", title, elapsed(), traceback.format_exc())
        if email:
            reason = f"{type(error).__name__}: {error}"
            notify.send(f"KpMS failed: {title}", f"Stopped after {elapsed()}.\n\n{reason}\n\nLog file: {path}")
        sys.exit(1)
    log.info("%s finished in %s", title, elapsed())
    for line in summary:
        log.info("  %s", line)
    if email:
        notify.send(f"KpMS finished: {title}", "\n".join([f"Finished in {elapsed()}.", "", *summary, "", f"Log file: {path}"]))


# --- Preparation (notebooks 1 and 2) ---


def load_pose(recordings):
    paths = [str(ho.CHUNKS / f"{r}.csv") for r in recordings]
    coordinates, confidences, _ = kpms.load_keypoints(paths, "anipose")
    return ho.clean_pose(coordinates, confidences)


def prepare(profile):
    """Download the data, set up the project and fit the PCA, unless this is already done.

    Returns the formatted data of the profile, their metadata and the PCA.
    """
    log.info("Checking the pose files in %s", ho.CHUNKS)
    available = [p.stem for p in ho.download_chunks()]

    if (PROJECT / "config.yml").exists() and (PROJECT / "pca.p").exists():
        log.info("Using the settings and the PCA found in %s", PROJECT)
    else:
        log.info("Setting up the project and fitting the PCA on all recordings")
        PROJECT.parent.mkdir(parents=True, exist_ok=True)
        if not (PROJECT / "config.yml").exists():
            kpms.setup_project(PROJECT_DIR, bodyparts=ho.BODYPARTS, skeleton=ho.SKELETON, video_dir="")
        kpms.update_config(  # same values as in notebook 2
            PROJECT_DIR,
            use_bodyparts=ho.USE_BODYPARTS,
            anterior_bodyparts=["snout"],
            posterior_bodyparts=["tailBase"],
            fps=ho.FPS,
            latent_dim=8,
            kappa=3e5,
            sigmasq_loc=0.5,
        )
        data, _ = kpms.format_data(*load_pose(available), **config())
        kpms.save_pca(kpms.fit_pca(**data, **config()), PROJECT_DIR)

    recordings = ho.select_recordings(available, PER_RAT[profile])
    data, metadata = kpms.format_data(*load_pose(recordings), **config())
    log.info("%d recordings, %d frames", len(recordings), int(data["mask"].sum()))
    return data, metadata, kpms.load_pca(PROJECT_DIR)


# --- Fitting (notebook 3) ---


def last_iteration(name):
    """Last snapshot saved for a model, or None."""
    path = PROJECT / name / "checkpoint.h5"
    if not path.exists():
        return None
    with h5py.File(path, "r") as f:
        return max(int(i) for i in f["model_snapshots"])


def check_name(name, settings, resume):
    """Refuse to touch an existing model, unless it is resumed with the same settings."""
    folder = PROJECT / name
    record = folder / "run_settings.json"
    if last_iteration(name) is None:
        return
    if not resume:
        raise SystemExit(
            f"The model '{name}' already exists in {folder}. Choose another --name, "
            "add --resume to continue it, or delete that folder."
        )
    if not record.exists():
        raise SystemExit(f"The model '{name}' was not made by these scripts, so it cannot be resumed here.")
    if json.loads(record.read_text(encoding="utf-8")) != settings:
        raise SystemExit(f"The model '{name}' was started with other settings. They are in {record}.")


def fit(name, settings, data, metadata, pca, low_memory=False):
    """Fit the AR model, then the full model. Continues from the last snapshot, if there is one."""
    kappa, ar_iters = settings["kappa"], settings["ar_iters"]
    total = ar_iters + settings["full_iters"]
    options = dict(parallel_message_passing=False if low_memory else None)
    done = last_iteration(name) or 0

    (PROJECT / name).mkdir(exist_ok=True)
    (PROJECT / name / "run_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    if done < ar_iters:
        log.info("%s, stage 1: AR model, kappa %g, %d iterations", name, kappa, ar_iters)
        model = kpms.init_model(data, metadata=metadata, pca=pca, seed=settings["seed"], **config())
        model = kpms.update_hypparams(model, kappa=kappa)
        kpms.fit_model(model, data, metadata, PROJECT_DIR, name, ar_only=True, num_iters=ar_iters, **options, **config())
        _check_reached(name, ar_iters)
        done = ar_iters

    if done < total:
        log.info("%s, stage 2: full model, kappa %g, from iteration %d to %d", name, kappa / KAPPA_RATIO, done, total)
        model, data, metadata, _ = kpms.load_checkpoint(PROJECT_DIR, name, iteration=done)
        model = kpms.update_hypparams(model, kappa=kappa / KAPPA_RATIO)
        kpms.fit_model(
            model, data, metadata, PROJECT_DIR, name,
            ar_only=False, start_iter=done, num_iters=total, **options, **config(),
        )
        _check_reached(name, total)
    plt.close("all")


def _check_reached(name, iteration):
    # KpMS returns normally when a fit is interrupted or produces NaNs, so check
    if last_iteration(name) != iteration:
        raise RuntimeError(
            f"{name} stopped early: its last snapshot is iteration {last_iteration(name)} instead of {iteration}. "
            "The messages printed above say why."
        )
