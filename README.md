# Keypoint-MoSeq hands-on: 3D rat poses

Test runs of [Keypoint-MoSeq](https://github.com/dattalab/keypoint-moseq) 0.8.10 on the 3D poses of
[Fayat & Dugué, EBRAINS](https://doi.org/10.25493/8ATR-V87) (`data/3D_pose/by_chunks`, CC BY),
compared with the KpMS 0.5.2 labels published in the same dataset.

**Keypoint-MoSeq links:** [GitHub repository](https://github.com/dattalab/keypoint-moseq) ·
[documentation](https://keypoint-moseq.readthedocs.io/en/stable/)

## Install

The environment is managed with [uv](https://docs.astral.sh/uv/getting-started/installation/). `uv.lock` fixes every
package version, and uv downloads Python 3.13 if it is missing.

On a CPU:

```bash
uv sync
uv run jupyter lab
```

On Linux with an NVIDIA GPU:

```bash
uv sync --extra cuda
uv run --extra cuda jupyter lab
```

Keep `--extra cuda` in both commands, so that the environment always includes the GPU packages.

## Notebooks

Run them in order. **[docs/running.md](docs/running.md) is the full guide**: remote GPU machines, run times, checking a
fit, fitting more models, resuming, and common errors.

| Notebook | What it does |
|---|---|
| `01_get_and_check_data` | downloads the 516 chunks (866 MB), checks gaps, dropped frames, scores and units |
| `02_format_and_pca` | cleans the poses, sets up the KpMS project, fits the PCA, checks it against the published run |
| `03_fit_model` | fits the model: `quick` profile (CPU) or `full` profile (published settings, GPU) |
| `04_compare_with_published` | durations, usage, agreement with the six published runs, trajectory plots |

Notebooks 3 and 4 use the `quick` profile unless told otherwise:

```bash
KPMS_PROFILE=full uv run --extra cuda jupyter lab
```

`handson.py` holds the download and cleaning code. Data go to `data/` and models to `projects/`, both
ignored by git. Set `KPMS_DATA` or `KPMS_PROJECTS` to put them elsewhere.

## Settings

They follow the published KpMS 0.5.2 run, as described in Table 3 of the dataset's descriptor and in its script
(`keypoint_moseq/src/project.py` in the private repository `TheSpatialBrain/revision_fayat`):

- ten keypoints (no `tailMiddle`, no `tailTip`), heading from `tailBase` to `snout`
- coordinates in **millimetres** (the files are in metres)
- coordinates with a score below 0.6 set to NaN, then interpolated
- 8 components
- kappa 3e5 for the 50 AR iterations, then 3e4 for the 500 full-model iterations
- `sigmasq_loc` left at KpMS's default, 0.5

What still differs from the published run:

- KpMS 0.8.10 computes in single precision by default; 0.5.2 used double precision.
- The published run used `parallel_message_passing=False`. Here KpMS chooses: parallel on a GPU, serial on a CPU.

KpMS 0.8 also offers `estimate_sigmasq_loc` and `outlier_removal`. Neither was part of the published run, so
neither is applied here.

One chunk is one recording. Earlier fits on whole blocks produced false "teleportation" syllables at the
3-second pauses between chunks.
