"""Run Keypoint-MoSeq from start to finish, without a notebook.

Downloads the data if needed, sets up the project, fits the model in two stages,
orders the syllables, saves the results and the trajectory plots, and can send an
email at the end.

    uv run python scripts/run_model.py --profile quick --name my_test
    uv run python scripts/run_model.py --profile full --name full_1 --email
"""

import argparse

import numpy as np
import pandas as pd

import common
from common import PROJECT, PROJECT_DIR, config, ho, kpms, log


def main():
    parser = argparse.ArgumentParser(description="Fit one Keypoint-MoSeq model.")
    parser.add_argument("--name", required=True, help="name of the model, and of its folder")
    parser.add_argument("--profile", choices=["quick", "full"], default="quick",
                        help="quick: 16 chunks, a test. full: all 516 chunks (default: quick)")
    parser.add_argument("--kappa", type=float, default=3e5,
                        help="kappa of stage 1; stage 2 uses a tenth of it (default: 3e5)")
    parser.add_argument("--seed", type=int, default=0, help="random seed; change it to fit another model (default: 0)")
    parser.add_argument("--ar-iters", type=int, default=50, help="iterations of stage 1 (default: 50)")
    parser.add_argument("--full-iters", type=int, help="iterations of stage 2 (default: 100 for quick, 500 for full)")
    parser.add_argument("--resume", action="store_true", help="continue a model that was interrupted")
    parser.add_argument("--low-memory", action="store_true", help="slower, but needs less GPU memory")
    parser.add_argument("--csv", action="store_true", help="also save the results as one CSV file per recording")
    parser.add_argument("--email", action="store_true", help="send an email at the end (see notify.example.toml)")
    args = parser.parse_args()
    if args.full_iters is None:
        args.full_iters = {"quick": 100, "full": 500}[args.profile]

    settings = dict(profile=args.profile, kappa=args.kappa, seed=args.seed,
                    ar_iters=args.ar_iters, full_iters=args.full_iters)
    common.check_name(args.name, settings, args.resume)

    with common.unattended(f"model {args.name}", args.email) as summary:
        log.info("Settings: %s", settings)
        data, metadata, pca = common.prepare(args.profile)
        common.fit(args.name, settings, data, metadata, pca, args.low_memory)

        log.info("Ordering the syllables and saving the results")
        kpms.reindex_syllables_in_checkpoint(PROJECT_DIR, args.name)
        model, _, metadata, _ = kpms.load_checkpoint(PROJECT_DIR, args.name)
        results = kpms.extract_results(model, metadata, PROJECT_DIR, args.name, overwrite=True)
        if args.csv:
            kpms.save_results_as_csv(results, PROJECT_DIR, args.name)

        labels = {k: r["syllable"] for k, r in results.items()}
        usage = pd.Series(np.concatenate(list(labels.values()))).value_counts(normalize=True)
        summary += [
            f"Settings: {settings}",
            f"Median syllable duration: {1000 * np.median(ho.run_durations(labels)):.0f} ms",
            f"Syllables used more than 0.5 % of the time: {(usage > 0.005).sum()}",
            f"Model folder: {PROJECT / args.name}",
        ]

        log.info("Drawing the trajectory plots")
        coordinates, _ = common.load_pose(sorted(results))
        coordinates = {k: kpms.interpolate_keypoints(v, np.isnan(v).any(-1)) for k, v in coordinates.items()}
        kpms.generate_trajectory_plots(
            coordinates, results, PROJECT_DIR, args.name,
            save_gifs=False, save_individually=False, interactive=False, **config(),
        )


if __name__ == "__main__":
    main()
