"""Fit one model per value of kappa, and compare their syllable durations.

Run the same command again after an interruption: finished models are skipped and
an unfinished one continues from its last snapshot.

    uv run python scripts/kappa_scan.py --profile full --kappas 1e5 3e5 1e6 --email
"""

import argparse

import pandas as pd

import common
from common import PROJECT, PROJECT_DIR, ho, kpms, log, plt


def main():
    parser = argparse.ArgumentParser(description="Scan kappa.")
    parser.add_argument("--kappas", type=float, nargs="+", default=[3e4, 1e5, 3e5, 1e6, 3e6],
                        help="values for stage 1; stage 2 uses a tenth of them (default: 3e4 1e5 3e5 1e6 3e6)")
    parser.add_argument("--profile", choices=["quick", "full"], default="quick",
                        help="quick: 16 chunks, a test. full: all 516 chunks (default: quick)")
    parser.add_argument("--name", help="prefix of the model names (default: scan_quick or scan_full)")
    parser.add_argument("--ar-iters", type=int, default=50, help="iterations of stage 1 (default: 50)")
    parser.add_argument("--full-iters", type=int, default=200, help="iterations of stage 2 (default: 200)")
    parser.add_argument("--low-memory", action="store_true", help="slower, but needs less GPU memory")
    parser.add_argument("--email", action="store_true", help="send an email at the end (see notify.example.toml)")
    args = parser.parse_args()
    prefix = args.name or f"scan_{args.profile}"
    kappas = sorted(set(args.kappas))

    models = {  # KpMS's plot_kappa_scan expects these names
        f"{prefix}-{kappa}": dict(profile=args.profile, kappa=kappa, seed=0,
                                  ar_iters=args.ar_iters, full_iters=args.full_iters)
        for kappa in kappas
    }
    for name, settings in models.items():
        common.check_name(name, settings, resume=True)

    with common.unattended(f"kappa scan {prefix}", args.email) as summary:
        log.info("Kappas: %s", ", ".join(f"{k:g}" for k in kappas))
        data, metadata, pca = common.prepare(args.profile)
        for i, (name, settings) in enumerate(models.items(), 1):
            log.info("Model %d of %d", i, len(models))
            common.fit(name, settings, data, metadata, pca, args.low_memory)

        figure, durations = kpms.plot_kappa_scan(kappas, PROJECT_DIR, prefix)
        figure.savefig(PROJECT / f"{prefix}.pdf")
        plt.close(figure)
        table = pd.DataFrame({"kappa": kappas, "median_duration_ms": (1000 * durations / ho.FPS).round()})
        table.to_csv(PROJECT / f"{prefix}.csv", index=False)
        summary += [
            f"kappa {k:g}: median syllable duration {d:.0f} ms" for k, d in table.itertuples(index=False)
        ]
        summary.append(f"Figure and table: {PROJECT / prefix}.pdf and .csv")


if __name__ == "__main__":
    main()
