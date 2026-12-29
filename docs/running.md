# Running the notebooks

1. [Before you start](#before-you-start)
2. [First run: the quick profile](#first-run-the-quick-profile)
3. [The full fit](#the-full-fit)
4. [Working on a remote machine](#working-on-a-remote-machine)
5. [Is the fit good?](#is-the-fit-good)
6. [Changing kappa](#changing-kappa)
7. [Fitting another model](#fitting-another-model)
8. [Resuming an interrupted fit](#resuming-an-interrupted-fit)
9. [Files that are written](#files-that-are-written)
10. [Problems and fixes](#problems-and-fixes)

## Before you start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and git. Everything else is installed by uv:

```bash
git clone https://github.com/TheSpatialBrain/keypoint-moseq-hands-on
cd keypoint-moseq-hands-on
uv sync                  # without a GPU
uv sync --extra cuda     # Linux with an NVIDIA GPU
```

The commands below are for a GPU machine. Without a GPU, leave out `--extra cuda`.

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

## First run: the quick profile

Do this once on every new machine. It fits 16 chunks, 3 % of the data, and shows that everything works.

```bash
uv run --extra cuda jupyter lab
```

Open the notebooks in order, 1 to 4, and choose *Run > Run All Cells* in each. Then check:

- **Notebook 2, first cell:** "Devices" lists your GPU, if you have one.
- **Notebook 2, PCA:** 90 % of the variance is reached with 8 components.
- **Notebook 2, last cell:** the heading differs from the published one by about 1.3 degrees.
- **Notebook 4:** the tables and figures appear. Do not interpret the syllables: with so little data the model
  finds about 8 of them, lasting longer than in the published runs.

Running a notebook changes its saved outputs, so git shows it as modified. To go back to the version in the
repository, use `git restore notebooks/`, which also discards your own edits to the notebooks.

## The full fit

The `full` profile uses all 516 chunks and the published settings. Notebooks 1 and 2 are the same for both profiles,
so if you have run them, only 3 and 4 are left.

**In JupyterLab**, set the profile before starting it:

```bash
KPMS_PROFILE=full uv run --extra cuda jupyter lab
```

You can also replace the `PROFILE = ...` line in notebook 3 with `PROFILE = "full"`, and the `model_name = ...` line in
notebook 4 with `model_name = "full"`.

**Without a browser**, which is safer for a fit that lasts hours:

```bash
KPMS_PROFILE=full uv run --extra cuda jupyter nbconvert --to notebook --execute \
    --output-dir projects/executed notebooks/03_fit_model.ipynb
```

The executed copy appears in `projects/executed/` at the end. Until then, follow the fit through
`projects/rats3d/full/fitting_progress.pdf`, which is redrawn every 25 iterations. The last one is iteration 550.
Then run notebook 4 in the same way.

## Working on a remote machine

Replace `user@gpu-machine` with your own login. If the machine is only reachable through a gateway, add
`-J user@gateway` after each `ssh`.

**Keep the fit alive.** A program started over SSH stops when the connection drops, unless it runs inside `tmux`:

```bash
ssh user@gpu-machine
tmux new -s kpms          # start a session
# ... run the nbconvert command from the previous section ...
# press Ctrl+B, then D, to leave it running; you can now log out
tmux attach -t kpms       # come back to it later
```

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

Do not tune kappa on the `quick` profile, because its effect depends on the amount of data. The KpMS documentation has
code for an [automatic scan](https://keypoint-moseq.readthedocs.io/en/latest/advanced.html#automatic-kappa-scan).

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

To replace a model on purpose, delete its folder first, for example `projects/rats3d/quick`.

## Resuming an interrupted fit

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
| `projects/rats3d/<model>/trajectory_plots/` | notebook 4 | typical movement of each syllable |

`<model>` is `quick`, `full` or the name you chose. Git ignores `data/` and `projects/`, so back up the models you want
to keep. To store them elsewhere, set `KPMS_DATA` and `KPMS_PROJECTS` to full paths before starting Jupyter.

If you change the cleaning, the keypoints or the PCA in notebook 2, run it again, then fit under a new model name.

## Problems and fixes

| What you see | Cause and fix |
|---|---|
| Only `cpu:0` under "Devices" on a GPU machine | The GPU packages are missing. Use `--extra cuda` in both `uv sync` and `uv run`, then restart the kernel. If it persists, check that `nvidia-smi` works. |
| `MemoryError`, or the GPU runs out of memory | Another program or notebook may hold the GPU (see "Shared GPU"). Otherwise add `parallel_message_passing=False` to both `fit_model` calls in notebook 3: slower, but lighter. |
| `results.h5 already contains results for ... recording(s)` | The model name was used before. Its earlier snapshots are already gone, but the new fit is complete: delete the old `results.h5` and run the last cell again. |
| `a checkpoint for that model already exists ..., saved from different data` | The model name was used with other recordings. Choose a new name, or delete the model folder. |
| `KeyError` in the first cell of notebook 3 | `KPMS_PROFILE` must be exactly `quick` or `full`. |
| `config.yml` or `pca.p` not found | Run notebook 2 first. |
| `results.h5` not found in notebook 4 | Notebook 3 did not finish for this model, or notebook 4 is looking at another `model_name`. |
| `size or checksum does not match` | The download was cut. Run the cell again: complete files are skipped. |
| The first iteration is slow | Normal. The code is being compiled; later sessions reuse it. |

For KpMS itself, see its [tutorial](https://keypoint-moseq.readthedocs.io/en/stable/modeling.html) and
[FAQ](https://keypoint-moseq.readthedocs.io/en/stable/FAQs.html).
