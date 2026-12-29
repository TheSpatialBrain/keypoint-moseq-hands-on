# Keypoint-MoSeq hands-on: 3D rat poses

Test runs of [Keypoint-MoSeq](https://github.com/dattalab/keypoint-moseq) 0.8.10 on the 3D poses of
[Fayat & Dugué, EBRAINS](https://doi.org/10.25493/8ATR-V87) (`data/3D_pose/by_chunks`, CC BY),
compared with the KpMS 0.5.2 labels published in the same dataset.

**Keypoint-MoSeq links:** [GitHub repository](https://github.com/dattalab/keypoint-moseq) ·
[documentation](https://keypoint-moseq.readthedocs.io/en/stable/)

## Install

| System | Supported | Runs on |
|---|---|---|
| Linux, 64-bit | yes | CPU, or NVIDIA GPU |
| Windows 10 or 11, 64-bit Intel or AMD | yes | CPU; NVIDIA GPU only through [WSL2](docs/running.md#windows-with-an-nvidia-gpu-wsl2) |
| Mac with Apple silicon, macOS 13 or later | yes | CPU |
| Mac with an Intel processor, macOS 14 or later | yes, with older package versions | CPU |
| Windows on ARM | no | |

No GPU is needed: the full fit takes several hours on a CPU.

**1. Install git and [uv](https://docs.astral.sh/uv/getting-started/installation/)**, then open a new terminal.

Windows, in PowerShell:

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id Microsoft.VCRedist.2015+.x64 -e
```

macOS, in Terminal:

```bash
xcode-select --install                               # git
curl -LsSf https://astral.sh/uv/install.sh | sh      # uv
```

Linux: install git with your package manager, then uv with the same `curl` command.

**2. Get the project and start it.** The commands are the same on every system:

```bash
git clone https://github.com/TheSpatialBrain/keypoint-moseq-hands-on
cd keypoint-moseq-hands-on
uv sync
uv run jupyter lab
```

On Linux or WSL2 with an NVIDIA GPU, use these last two lines instead:

```bash
uv sync --extra cuda
uv run --extra cuda jupyter lab
```

uv downloads Python 3.13 if it is missing, and `uv.lock` fixes every package version.

## Notebooks

Run them in order. **[docs/running.md](docs/running.md) is the full guide**: notes for each system, run times, remote
machines, checking a fit, fitting more models, resuming, and common errors.

| Notebook | What it does |
|---|---|
| `01_get_and_check_data` | downloads the 516 chunks (866 MB), checks gaps, dropped frames, scores and units |
| `02_format_and_pca` | cleans the poses, sets up the KpMS project, fits the PCA, checks it against the published run |
| `03_fit_model` | fits the model: `quick` profile (CPU) or `full` profile (published settings, GPU or several hours on a CPU) |
| `04_compare_with_published` | durations, usage, agreement with the six published runs, trajectory plots |

Notebooks 3 and 4 use the `quick` profile unless told otherwise. On Linux and macOS:

```bash
KPMS_PROFILE=full uv run jupyter lab
```

In Windows PowerShell:

```powershell
$env:KPMS_PROFILE = "full"
uv run jupyter lab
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
