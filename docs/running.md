# Running the notebooks

1. [Before you start](#before-you-start)
2. [Notes for each system](#notes-for-each-system)
3. [First run: the quick profile](#first-run-the-quick-profile)
4. [Your own copies of the notebooks](#your-own-copies-of-the-notebooks)
5. [The full fit](#the-full-fit)
6. [Working on a remote machine](#working-on-a-remote-machine)
7. [Is the fit good?](#is-the-fit-good)
8. [Changing kappa](#changing-kappa)
9. [Fitting another model](#fitting-another-model)
10. [Resuming an interrupted fit](#resuming-an-interrupted-fit)
11. [Files that are written](#files-that-are-written)
12. [Problems and fixes](#problems-and-fixes)

## Before you start

Install the project as described in the [README](../README.md#install). Then two conventions hold in this guide:

- **GPU:** the commands are written for a CPU. On Linux or WSL2 with an NVIDIA GPU, add `--extra cuda` after `uv run`,
  every time.
- **Settings:** some options are set through a variable such as `KPMS_PROFILE`. How to do that depends on the terminal:

  | Terminal | How | Lasts |
  |---|---|---|
  | Linux, macOS, WSL2 | `KPMS_PROFILE=full uv run jupyter lab` | this command only |
  | Windows PowerShell | `$env:KPMS_PROFILE = "full"`, then `uv run jupyter lab` | until the window is closed |

  In PowerShell, `Remove-Item Env:KPMS_PROFILE` goes back to the default.

**Time and memory.** Measured on a 2-core cloud machine without a GPU, except where noted:

| Notebook | First run | Later runs | Peak memory |
|---|---|---|---|
| 1 | 2 min, downloads 866 MB | 25 s | 1.5 GB |
| 2 | 4 min, downloads 2.7 GB of published labels | 25 s | 2.3 GB |
| 3, `quick` | 5 min | same | not measured |
| 3, `full`, CPU | about 7 h (estimated from a few iterations) | same | 6.3 GB |
| 3, `full`, GPU | not measured; KpMS 0.5.2 took about 2 h 20 min | same | see below |
| 4 | under 1 min | same | 1.9 GB |

The KpMS documentation puts GPU memory at about 0.5 GB plus 0.05 MB per 100 frames, for 4 components. This dataset
has 891,052 frames and uses 8 components, so expect more than 1 GB. If the largest steps do not fit, KpMS 0.8 splits
them, which is slower.

**Disk.** About 1 GB for the data, 2 GB for the environment (several more with the GPU packages), and 3 GB for each
`full` model.

## Notes for each system

### Windows

- Use **PowerShell**, not Git Bash: the Windows commands in this guide are written for it.
- Put the project in a short path outside OneDrive, such as `C:\work\keypoint-moseq-hands-on`. Long paths can make the
  installation fail, and OneDrive would try to synchronise several GB of data.
- **Do not keep `fitting_progress.pdf` open in Acrobat during a fit.** Acrobat locks the file, KpMS then cannot update
  it, and the fit stops with a `PermissionError`. Look at a copy instead:

  ```powershell
  Copy-Item projects\rats3d\full\fitting_progress.pdf $env:TEMP\progress.pdf
  Invoke-Item $env:TEMP\progress.pdf
  ```

- Before a long fit, set the computer never to sleep, in *Settings > System > Power*.

### Windows with an NVIDIA GPU (WSL2)

JAX, which KpMS uses for its computations, has no GPU version for Windows itself. The GPU works through WSL2, a Linux
system inside Windows. The JAX and KpMS documentation both call this experimental.

1. Install the current NVIDIA driver in Windows. Do not install a driver inside Linux.
2. In PowerShell as administrator, run `wsl --install`, then restart the computer.
3. Open *Ubuntu* from the Start menu and check that `nvidia-smi` lists the GPU.
4. In that Ubuntu window, follow the **Linux** instructions, with `--extra cuda`. Clone the project into your Linux home
   folder (`cd ~`), not under `/mnt/c`, where file access is slow.

### macOS

- The fit runs on the CPU. JAX does not support the GPU of a Mac.
- To keep the Mac awake during a long fit, put `caffeinate -i` before `uv run`. On a laptop, also leave the lid open and
  the charger connected.
- **Intel Macs** get older versions of a few packages, among them JAX 0.4.38 instead of 0.12.2, because newer ones are no
  longer published for them. The same settings then give a somewhat different model than on other systems.

## First run: the quick profile

Do this once on every new machine. It fits 16 chunks, 3 % of the data, and shows that everything works.

```bash
uv run jupyter lab
```

Open your [own copies](#your-own-copies-of-the-notebooks) of the notebooks in order, 1 to 4, and choose *Run > Run All Cells* in each. Then check:

- **Notebook 2, first cell:** "Devices" lists your GPU, if you have one.
- **Notebook 2, PCA:** 90 % of the variance is reached with 8 components.
- **Notebook 2, last cell:** the heading differs from the published one by about 1.3 degrees.
- **Notebook 4:** the tables and figures appear. Do not interpret the syllables: with so little data the model
  finds about 8 of them, lasting longer than in the published runs.

## Your own copies of the notebooks

Running a notebook changes its saved outputs. Git then sees it as modified, and `git pull` refuses to update it. To avoid
this, run copies whose names start with `my_`, which git ignores:

```bash
uv run python scripts/copy_notebooks.py
```

The copies must stay in the `notebooks` folder, where they find `handson.py`. The command never replaces an existing copy.
You can also make copies by hand, for example `my_03_test.ipynb`.

**To update the project,** run `git pull`, then `uv sync`. Your copies do not change. To get the new version of a notebook,
rename or delete your copy and run the command again.

**If you ran an original notebook and `git pull` refuses,** `git restore notebooks/` puts the originals back. This discards
your changes to them, but does not touch your `my_` copies. To keep your changes, first save the notebook under a `my_`
name.

## The full fit

The `full` profile uses all 516 chunks and the published settings. Notebooks 1 and 2 are the same for both profiles,
so if you have run them, only 3 and 4 are left.

**In JupyterLab**, set the profile before starting it. On Linux and macOS:

```bash
KPMS_PROFILE=full uv run jupyter lab
```

In Windows PowerShell:

```powershell
$env:KPMS_PROFILE = "full"
uv run jupyter lab
```

On any system, you can instead replace the `PROFILE = ...` line in notebook 3 with `PROFILE = "full"`, and the
`model_name = ...` line in notebook 4 with `model_name = "full"`.

**With a script**, the best choice for a fit that lasts hours, especially on a remote machine:

```bash
uv run python scripts/run_model.py --profile full --name full
```

See [Long runs on a remote GPU machine](long_runs.md). Use `--name full` only if you have no model of that name yet.

**As a notebook, without a browser.** On Linux and macOS:

```bash
KPMS_PROFILE=full uv run jupyter nbconvert --to notebook --execute --output-dir projects/executed notebooks/03_fit_model.ipynb
```

In Windows PowerShell:

```powershell
$env:KPMS_PROFILE = "full"
uv run jupyter nbconvert --to notebook --execute --output-dir projects/executed notebooks/03_fit_model.ipynb
```

The executed copy appears in `projects/executed/` at the end. Until then, follow the fit through
`projects/rats3d/full/fitting_progress.pdf`, which is redrawn every 25 iterations. The last one is iteration 550.
Then run notebook 4 in the same way.

## Working on a remote machine

This section assumes that the remote machine runs Linux, with an NVIDIA GPU. The `ssh` commands also work from Windows
PowerShell and the macOS Terminal. Replace `user@gpu-machine` with your own login. If the machine is only reachable
through a gateway, add `-J user@gateway` after each `ssh`.

**For a fit of several hours, use the scripts** instead of the notebooks: they run in the background and send an email at
the end. The tutorial [Long runs on a remote GPU machine](long_runs.md) explains this step by step, including `tmux`, which
keeps a program running after you disconnect.

**Open JupyterLab in your own browser.** On the GPU machine, inside `tmux`:

```bash
KPMS_PROFILE=full uv run --extra cuda jupyter lab --no-browser --port 8888
```

On your laptop, in a second terminal that stays open:

```bash
ssh -N -L 8888:localhost:8888 user@gpu-machine
```

Then open the `http://localhost:8888/lab?token=...` address printed by JupyterLab. If port 8888 is taken, use another
number in both commands. If the connection drops, the fit goes on, but the notebook may lose the outputs printed
meanwhile. The checkpoint and `fitting_progress.pdf` are not affected.

**Shared GPU.** KpMS reserves 75 % of the GPU's memory as soon as it is imported. Look at `nvidia-smi` first, and shut
down notebooks you have finished with (*Kernel > Shut Down Kernel*). To choose one GPU of several, put
`CUDA_VISIBLE_DEVICES=1` in front of the command.

## Is the fit good?

**While it runs**, `fitting_progress.pdf` has four panels:

| Panel | What to look for |
|---|---|
| Frequency distribution | how much each syllable is used, from the most to the least frequent |
| Duration distribution | most syllables well under a second |
| Median duration | a plateau at the end of each stage; it may jump at iteration 50, when kappa changes |
| State sequence history | one row per snapshot of the same stretch of data; the last rows should look alike |

**At the end**, notebook 4 compares the model with the six published runs. On the full data they give:

| | Published runs |
|---|---|
| Median syllable duration | 367 ms (400 ms for run 1) |
| Syllables above 0.5 % of the time | 24 to 27 |
| Syllables covering 95 % of the time | 22 to 24 |
| Agreement between two runs (AMI) | 0.59 to 0.68 |

A new model that agrees with the published runs about as well as they agree with each other, 0.59 to 0.68, is as close
as can be expected. Fits are random, so an identical result is not the goal.

Also look at the trajectory plots at the end of notebook 4: each syllable should be a recognisable movement, different
from the others.

## Changing kappa

Kappa sets how long syllables last: a **higher** kappa gives **longer** syllables. Change it if the median duration of
a `full` model is far from 367 ms.

1. In notebook 3, edit `KAPPA_AR, KAPPA_FULL = 3e5, 3e4`. Keep the second ten times smaller than the first, as in the
   published run. The `kappa` in notebook 2 is only a starting value, which notebook 3 replaces.
2. Give the model a new name (next section).

Do not tune kappa on the `quick` profile, because its effect depends on the amount of data. To compare
several values, use the [kappa scan script](long_runs.md#4-choose-kappa-with-a-scan).

## Fitting another model

> **Rerunning notebook 3 under an existing model name destroys the earlier fit.** Its snapshots after iteration 0 are
> deleted when stage 1 starts, and the last cell then fails because the old `results.h5` is still there.

Before a second fit, change two lines in notebook 3:

1. In the first code cell, the name:

   ```python
   model_name = "full_seed1"      # instead of model_name = PROFILE
   ```

2. In stage 1, the random seed. KpMS always starts from seed 0, so without this the second model would be nearly the
   same as the first:

   ```python
   model = kpms.init_model(data, metadata=metadata, pca=pca, seed=1, **config())
   ```

In notebook 4, set the same `model_name` in the first code cell.

With the script, the same is done by `--name full_seed1 --seed 1`, and an existing model is never overwritten.

Once you have at least three models with different seeds, made with the script, notebook 5 compares them and helps you choose
one. They must be fitted to the same data, and their names must start with `run_`.

To replace a model on purpose, delete its folder first, for example `projects/rats3d/quick`.

## Resuming an interrupted fit

For a model started with a script, see [here](long_runs.md#8-resume-after-an-interruption). This section is for notebook 3.

A snapshot is saved every 25 iterations, so at most 25 are lost. **Do not run the stage 1 cell again**: it would delete
the snapshots.

1. Restart the kernel and run the first two code cells of notebook 3 (settings, then data). Use the same profile and
   model name as before.
2. Skip the stage 1 and stage 2 cells. Add a cell with this code and run it:

   ```python
   model, data, metadata, current_iter = kpms.load_checkpoint(project_dir, model_name)
   print("resuming from iteration", current_iter)
   assert current_iter >= SETTINGS["ar_iters"], "stage 1 was not finished: delete the model folder and start again"

   model = kpms.update_hypparams(model, kappa=KAPPA_FULL)
   model, _ = kpms.fit_model(
       model, data, metadata, project_dir, model_name,
       ar_only=False, start_iter=current_iter,
       num_iters=SETTINGS["ar_iters"] + SETTINGS["full_iters"], **config(),
   )
   ```

3. Run the last cell of the notebook, which orders the syllables and saves the results.

## Files that are written

| Path | Written by | Contents |
|---|---|---|
| `data/by_chunks/` | notebook 1 | the 516 pose files |
| `data/published_labels/` | notebook 2 or 4 | small copy of the published labels |
| `projects/rats3d/config.yml` | notebook 2 | KpMS settings |
| `projects/rats3d/pca.p` and `pcs-*.pdf` | notebook 2 | the PCA and its plots |
| `projects/rats3d/<model>/checkpoint.h5` | notebook 3 | all snapshots of the fit |
| `projects/rats3d/<model>/fitting_progress.pdf` | notebook 3 | the progress plots |
| `projects/rats3d/<model>/results.h5` | notebook 3 | syllable, latent state, centroid and heading for each frame |
| `projects/rats3d/<model>/trajectory_plots/` | notebook 4, `run_model.py` | typical movement of each syllable |
| `projects/rats3d/<model>/run_settings.json` | scripts | settings of the run |
| `projects/rats3d/model_comparison.csv` | notebook 5 | EML score and syllable statistics of each model |
| `projects/logs/` | scripts | one log file per run |

`<model>` is `quick`, `full` or the name you chose. Git ignores `data/` and `projects/`, so back up the models you want
to keep. To store them elsewhere, set `KPMS_DATA` and `KPMS_PROJECTS` to full paths before starting Jupyter.

If you change the cleaning, the keypoints or the PCA in notebook 2, run it again, then fit under a new model name.

## Problems and fixes

| What you see | Cause and fix |
|---|---|
| Only `cpu:0` under "Devices" on a GPU machine | On Windows itself and on a Mac this is normal: only the CPU is supported there. On Linux or WSL2, the GPU packages are missing. Use `--extra cuda` in both `uv sync` and `uv run`, then restart the kernel. If it persists, check that `nvidia-smi` works. |
| `The current Python platform is not compatible with the lockfile's supported environments` | The system is not supported, for example Windows on ARM. See the table in the README. |
| Windows: `DLL load failed` when JAX or KpMS is imported | Install the Visual C++ runtime: `winget install --id Microsoft.VCRedist.2015+.x64 -e`, then restart the terminal. |
| Windows: `KPMS_PROFILE=full` is not recognised | That is the Linux and macOS form. Use `$env:KPMS_PROFILE = "full"`. |
| Windows: `PermissionError` on `fitting_progress.pdf` | A PDF viewer has the file open. Close it and [resume the fit](#resuming-an-interrupted-fit). |
| Mac: the installation tries to compile OpenCV | macOS is too old. Version 13 is needed on Apple silicon, 14 on Intel. |
| `MemoryError`, or the GPU runs out of memory | Another program or notebook may hold the GPU (see "Shared GPU"). Otherwise add `parallel_message_passing=False` to both `fit_model` calls in notebook 3: slower, but lighter. |
| `results.h5 already contains results for ... recording(s)` | The model name was used before. Its earlier snapshots are already gone, but the new fit is complete: delete the old `results.h5` and run the last cell again. |
| `a checkpoint for that model already exists ..., saved from different data` | The model name was used with other recordings. Choose a new name, or delete the model folder. |
| `KeyError` in the first cell of notebook 3 | `KPMS_PROFILE` must be exactly `quick` or `full`. |
| `config.yml` or `pca.p` not found | Run notebook 2 first. |
| `results.h5` not found in notebook 4 | Notebook 3 did not finish for this model, or notebook 4 is looking at another `model_name`. |
| `size or checksum does not match` | The download was cut. Run the cell again: complete files are skipped. |
| `Your local changes to the following files would be overwritten by merge` | You ran an original notebook. See [Your own copies of the notebooks](#your-own-copies-of-the-notebooks). |
| The first iteration is slow | Normal. The code is being compiled; later sessions reuse it. |

For KpMS itself, see its [tutorial](https://keypoint-moseq.readthedocs.io/en/stable/modeling.html) and
[FAQ](https://keypoint-moseq.readthedocs.io/en/stable/FAQs.html).
