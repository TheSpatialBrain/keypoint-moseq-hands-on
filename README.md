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

WSL2 stands for *Windows Subsystem for Linux, version 2*: a Linux system that runs inside Windows.

**1. Check whether you have a usable GPU.** No GPU is needed, as the full fit takes several hours on a CPU.

macOS: nothing to check, go to step 2. Every Mac has a GPU, but JAX, which KpMS uses for its computations, cannot use it,
so KpMS always runs on the CPU.

Linux and Windows: run this in a terminal (PowerShell on Windows):

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```

- **It prints a table**, for example `NVIDIA GeForce RTX 3080, 10240 MiB, 580.95.05`: you have an NVIDIA GPU, and this is
  its model, memory and driver version. KpMS can use it if it is a GeForce GTX 900 or newer and the driver is version 525
  or newer. On Windows, that also takes WSL2; without it, KpMS runs on the CPU.
- **The command is not found or fails:** there is no NVIDIA GPU, or its driver is not installed. This lists the graphics
  cards of any brand:

  | System | Command |
  |---|---|
  | Linux | `lspci \| grep -iE "vga\|3d\|display"` |
  | Windows PowerShell | `(Get-CimInstance Win32_VideoController).Name` |

  If the list shows an NVIDIA card, install its driver from [nvidia.com/drivers](https://www.nvidia.com/drivers) or, on
  Linux, with your package manager, then try `nvidia-smi` again. If it shows only Intel or AMD, use the CPU.

**2. Install git and [uv](https://docs.astral.sh/uv/getting-started/installation/).**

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

**3. Get the project and start it.** Open a new terminal first, because one that was already open may not find `git` and
`uv`. The commands are the same on every system:

```bash
git clone https://github.com/TheSpatialBrain/keypoint-moseq-hands-on
cd keypoint-moseq-hands-on
uv sync
uv run jupyter lab
```

If step 1 found a usable NVIDIA GPU and you are on Linux or in WSL2, replace the last two lines with:

```bash
uv sync --extra cuda
uv run --extra cuda jupyter lab
```

uv downloads Python 3.13 if it is missing, and `uv.lock` fixes every package version.

## Notebooks

**Work on your own copies**, so that you can still get updates with `git pull`:

```bash
uv run python scripts/copy_notebooks.py
```

This makes `my_01_...ipynb`, `my_02_...ipynb` and so on in the `notebooks` folder. Git ignores them.

Run them in order. **[docs/running.md](docs/running.md) is the full guide**: notes for each system, run times, remote
machines, checking a fit, fitting more models, resuming, and common errors.

| Notebook | What it does |
|---|---|
| `01_get_and_check_data` | downloads the 516 chunks (866 MB), checks gaps, dropped frames, scores and units |
| `02_format_and_pca` | cleans the poses, sets up the KpMS project, fits the PCA, checks it against the published run |
| `03_fit_model` | fits the model: `quick` profile (CPU) or `full` profile (published settings, GPU or several hours on a CPU) |
| `04_compare_with_published` | durations, usage, agreement with the six published runs, trajectory plots |
| `05_compare_models` | compares several models of yours by likelihood (EML) and agreement, to choose one |

Notebooks 3 and 4 use the `quick` profile unless told otherwise. On Linux and macOS:

```bash
KPMS_PROFILE=full uv run jupyter lab
```

In Windows PowerShell:

```powershell
$env:KPMS_PROFILE = "full"
uv run jupyter lab
```

## Scripts, for long runs

The full fit takes hours. These scripts do the work of the notebooks on their own, typically on a remote GPU machine, and
can send you an email when they end:

| Script | What it does |
|---|---|
| `scripts/run_model.py` | runs a complete model, from the download to the trajectory plots |
| `scripts/kappa_scan.py` | compares several values of kappa |

**[docs/long_runs.md](docs/long_runs.md) is a step-by-step tutorial**: `ssh`, `tmux`, email, kappa scan, full run.

## Files

`handson.py` holds the download and cleaning code. Data go to `data/` and models to `projects/`, both
ignored by git. Set `KPMS_DATA` or `KPMS_PROJECTS` to put them elsewhere.

## Automatic tests

GitHub installs the project and runs the five notebooks and the scripts, with the `quick` profile, on Linux and Windows for
each pull request that changes the code. To test on Macs too, add the label `test-mac` to the pull request, or start the
test by hand: *Actions > Test > Run workflow*. Mac minutes are the most expensive, so use them before a workshop or when
packages change. The settings are in `.github/workflows/test.yml`.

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
