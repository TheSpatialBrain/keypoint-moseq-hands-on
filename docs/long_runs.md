# Long runs on a remote GPU machine

A full model takes hours, even on a GPU. This tutorial shows how to start one on a remote workstation, log out, and
receive an email when it ends.

```
your laptop  --ssh-->  GPU workstation  -->  tmux session  -->  run_model.py  --email-->  you
(can be closed)                              (stays alive)
```

- **`ssh`** opens a terminal on the workstation.
- **`tmux`** keeps that terminal alive after you disconnect.
- **A script** does the work of notebooks 1 to 3, with no window and nothing to click.
- **An email** tells you that the run has finished, or that it has failed.

1. [Prepare the workstation](#1-prepare-the-workstation)
2. [Set up the email](#2-set-up-the-email)
3. [Rehearse with a short run](#3-rehearse-with-a-short-run)
4. [Choose kappa with a scan](#4-choose-kappa-with-a-scan)
5. [Run the full model](#5-run-the-full-model)
6. [Fit several models in a row](#6-fit-several-models-in-a-row)
7. [Bring the results back](#7-bring-the-results-back)
8. [Resume after an interruption](#8-resume-after-an-interruption)
9. [How the scripts work](#how-the-scripts-work)
10. [Problems and fixes](#problems-and-fixes)

The commands are for a Linux workstation with an NVIDIA GPU. Without a GPU, leave out `--extra cuda`. The scripts also run
on Windows and macOS: use an ordinary terminal instead of `tmux`, and leave it open.

## 1. Prepare the workstation

Connect to it, with your own login and machine name:

```bash
ssh user@gpu-machine
```

If it is only reachable through a gateway: `ssh -J user@gateway user@gpu-machine`.

Check the GPU, and that nobody else is using it. The process list at the bottom should be empty or nearly so:

```bash
nvidia-smi
```

Then [install the project](../README.md#install) there, with `uv sync --extra cuda`. Check that `tmux -V` prints a version.
If not, ask the administrator to install `tmux`.

## 2. Set up the email

The script sends the email from an account of yours, so it needs a password that programs can use.

1. **Get an app password.** For Gmail, switch on 2-Step Verification, then create one at
   [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords). It is not your normal password, and you
   can revoke it at any time. Many universities do not allow this for their own addresses: use another account to send,
   and your work address to receive.
2. **Create your settings file** in the project folder, readable only by you:

   ```bash
   cp notify.example.toml notify.toml
   chmod 600 notify.toml
   nano notify.toml          # fill it in; Ctrl+O saves, Ctrl+X leaves
   ```

3. **Send yourself a test email:**

   ```bash
   uv run --extra cuda python scripts/notify.py
   ```

> **Never write a password in a script.** Scripts are shared and committed to git, and git keeps every old version: deleting
> the password later does not remove it. Git ignores `notify.toml`, so it stays on this machine. The machine's
> administrators can still read it, so revoke the app password when you no longer need it.

You can skip this section and leave out `--email`. The same information is in the log file.

## 3. Rehearse with a short run

Always do this before a run of several hours. It takes a few minutes and tests every step.

Start a `tmux` session, then the script inside it:

```bash
tmux new -s kpms
uv run --extra cuda python scripts/run_model.py --profile quick --name test_1 --email
```

The first line of the log names the device. It must say `cuda:0`; if it says `cpu:0`, KpMS is not using the GPU.

Now leave the session: press **Ctrl+B**, release, then press **D**. The script goes on. You can type `exit` to log out and
close your laptop. To come back:

```bash
ssh user@gpu-machine
tmux attach -t kpms
```

| `tmux` | What it does |
|---|---|
| `tmux new -s kpms` | starts a session called `kpms` |
| Ctrl+B, then D | leaves it running |
| `tmux ls` | lists the sessions |
| `tmux attach -t kpms` | comes back to it |
| Ctrl+B, then `[` | scrolls up with the arrow keys; `q` to stop |
| `exit`, inside the session | closes it for good, and stops what runs in it |

Wait for the email before going on.

## 4. Choose kappa with a scan

Kappa sets how long syllables last, and its effect depends on the amount of data. The scan fits one model per value and
measures the median syllable duration of each:

```bash
uv run --extra cuda python scripts/kappa_scan.py --profile full --kappas 3e4 1e5 3e5 1e6 3e6 --email
```

It writes a figure and a table, `scan_full.pdf` and `scan_full.csv`, in `projects/rats3d/`. The email gives the durations.
Choose the kappa whose duration suits the behaviour you study, and if needed scan again around it with other values. For
this dataset, the published models used 3e5 and have a median duration of 367 ms.

By default each model has 50 + 200 iterations, which is enough to compare durations but not for a final model. These five
models take about twice as long as one full model, and about 8 GB of disk.

Add `--profile quick` to try the command in a few minutes. Do not use the kappa it suggests for the full data.

## 5. Run the full model

```bash
uv run --extra cuda python scripts/run_model.py --profile full --name full_1 --kappa 3e5 --email
```

This fits 50 iterations of the AR model, then 500 of the full model with a kappa ten times smaller, as in the published
run. With KpMS 0.5.2, that took about 2 h 20 min on a GPU. Leave the session with Ctrl+B, then D.

To look in from time to time without attaching:

```bash
ls -t projects/logs | head -1                     # name of the latest log
tail projects/logs/<that name>                    # its last lines
```

`projects/rats3d/full_1/fitting_progress.pdf` is redrawn every 25 iterations. The email gives the median syllable duration
and the number of syllables in use.

## 6. Fit several models in a row

Fits are random, so it is good practice to fit several models and compare them. Each needs its own name and its own seed.
KpMS always starts from the same random numbers, so without `--seed` the models would be nearly identical:

```bash
for i in 1 2 3 4 5 6; do
    uv run --extra cuda python scripts/run_model.py --profile full --name run_$i --seed $i --email || break
done
```

`|| break` stops the loop if a run fails. Each full model takes about 3 GB of disk.

Then open notebook 5, `05_compare_models`. It ranks the models by their expected marginal likelihood (EML), shows how much
they agree, and helps you choose one. It finds all the models whose name starts with `run_`, and needs their checkpoints, so
run it on the workstation.

## 7. Bring the results back

On your laptop, in the project folder:

```bash
mkdir -p projects/rats3d/full_1
scp user@gpu-machine:keypoint-moseq-hands-on/projects/rats3d/config.yml projects/rats3d/
scp user@gpu-machine:keypoint-moseq-hands-on/projects/rats3d/full_1/results.h5 projects/rats3d/full_1/
```

This replaces `config.yml` on your laptop. The checkpoint is large and only needed to continue or compare fits, so leave it
on the workstation.

Then open notebook 4, set `model_name = "full_1"` in its first code cell, and run it. It needs the pose files, so run
notebook 1 first if you have not done so on your laptop.

## 8. Resume after an interruption

A snapshot is saved every 25 iterations. If the machine restarts or the run is stopped:

- **`run_model.py`:** run the same command again with `--resume` at the end.
- **`kappa_scan.py`:** run the same command again. Finished models are skipped.

A model stopped during stage 1, the short AR stage, starts again from the beginning. The scripts refuse to resume a model
with other settings, and refuse to overwrite an existing model.

To stop a run yourself, attach to the session and press Ctrl+C.

## How the scripts work

| File | Role |
|---|---|
| `scripts/run_model.py` | one complete model: data, PCA, fit, results, trajectory plots |
| `scripts/kappa_scan.py` | one shorter model per kappa, then a figure and a table |
| `scripts/common.py` | the steps shared by both, taken from notebooks 1 to 3; log file and email |
| `scripts/notify.py` | sends the emails |
| `notify.example.toml` | model for your own `notify.toml` |

Add `--help` to either script to see all its options. If notebook 2 has already been run, the scripts use its settings and
its PCA. Otherwise they make them, with the same values.

To use this strategy in your own project, these are the ideas worth keeping:

- **Test the email before the work starts**, so that a wrong password is found now and not hours later.
- **Send an email on failure too.** Silence would otherwise look like a run that is still going.
- **Check that the work was really done.** KpMS returns without an error when a fit stops early, for example because of
  invalid numbers, so the script checks that the last snapshot is the expected one.
- **An email problem must never stop a run**: it is printed, and the run goes on.
- **Keep the settings next to the results.** Each model folder has a `run_settings.json`.
- **Draw figures without a window**, with `matplotlib.use("Agg")`, because there is no screen.

To adapt the scripts to other data, change the keypoints, the skeleton and `clean_pose` in `handson.py`, then the data
loading and the project settings in `scripts/common.py`.

## Problems and fixes

| What you see | Cause and fix |
|---|---|
| `Cannot log in to the mail server` | Check `notify.toml`. Gmail needs an app password. Some networks block outgoing email: try port 587, or ask the administrator. |
| The test email does not arrive | Look in the spam folder. |
| No email, and the run is no longer there | The machine restarted, or the process was killed, for example for lack of memory. A killed script cannot send anything. Look at the end of the log, then [resume](#8-resume-after-an-interruption). |
| `The model '...' already exists` | Choose another `--name`, add `--resume`, or delete the folder. |
| `... stopped early: its last snapshot is ...` | The fit was interrupted, or produced invalid numbers. The reason is printed above it in the terminal. |
| The log says `cpu:0` on a GPU machine | `--extra cuda` is missing, or `nvidia-smi` does not work. |
| The GPU runs out of memory | Somebody else may be using it: check `nvidia-smi`. Otherwise add `--low-memory` and resume: slower, but lighter. |
| `Unable to open file` or `truncated file` on `checkpoint.h5` | The run was killed while saving. Delete the model folder and start again. |

For questions about the fit itself, see [Running the notebooks](running.md#is-the-fit-good).
