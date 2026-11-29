"""
Measured transfer-learning experiment: does warm-starting from a GAN pretrained
on OTHER flower classes reduce the training time needed on new classes?

Setup (all Stage-I, 32x32, CPU):
  * source model: Stage-I trained on the 82 source classes
    (configs/flowers_stage1.yaml -> outputs/stage1_source/checkpoints/last.pt).
  * target task : the 20 held-out target classes, 80% train / 20% test images.
  * conditions on the target task, same hyper-parameters and epochs:
        scratch   random init (baseline)
        finetune  init G and D from the source model, fine-tune everything
        freezed   same, but FreezeD: first `--freeze_d` D blocks frozen
  * every `--eval_every` epochs: FID / KID on target_test (never trained on),
    logged against cumulative training seconds (evaluation time excluded).

Headline metric = time-to-quality:
    T_scratch = training seconds for `scratch` to first reach its best FID
    T_tl      = training seconds for a transfer run to first reach that FID
    saving    = 1 - T_tl / T_scratch
Reported twice: excluding and INCLUDING the one-off source pretraining cost.

    python scripts/transfer_experiment.py --epochs 120 --seeds 0 1 2
    python scripts/transfer_experiment.py --summarise_only   # re-analyse logs
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import load_config, train  # noqa: E402

CONDITIONS = ("scratch", "finetune", "freezed")


def read_metrics(path):
    with open(path) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def first_time_reaching(rows, thr, key="fid"):
    for r in rows:
        if r["epoch"] > 0 and r[key] <= thr:
            return r["train_seconds"], int(r["epoch"])
    return None, None


def summarise(out_root: Path, source_metrics: Path, seeds, key="fid"):
    pre = read_metrics(source_metrics)
    pre_seconds = pre[-1]["train_seconds"]
    per_seed = []
    for s in seeds:
        runs = {c: read_metrics(out_root / f"{c}_s{s}" / "metrics.csv") for c in CONDITIONS}
        sc = [r for r in runs["scratch"] if r["epoch"] > 0]
        best = min(r[key] for r in sc)
        t_s, ep_s = first_time_reaching(runs["scratch"], best, key)
        row = {"seed": s, f"scratch_best_{key}": best, "scratch_seconds": t_s, "scratch_epoch": ep_s,
               "scratch_final": sc[-1][key]}
        for c in ("finetune", "freezed"):
            t, ep = first_time_reaching(runs[c], best, key)
            tl = [r for r in runs[c] if r["epoch"] > 0]
            row[f"{c}_best_{key}"] = min(r[key] for r in tl)
            row[f"{c}_final"] = tl[-1][key]
            row[f"{c}_seconds"], row[f"{c}_epoch"] = t, ep
            row[f"{c}_epoch0_{key}"] = runs[c][0][key]      # quality before any target training
            if t is not None:
                row[f"{c}_saving_pct"] = round(100 * (1 - t / t_s), 1)
                row[f"{c}_saving_incl_pretrain_pct"] = round(100 * (1 - (t + pre_seconds) / t_s), 1)
            else:
                row[f"{c}_saving_pct"] = row[f"{c}_saving_incl_pretrain_pct"] = None
        per_seed.append(row)

    def agg(k):
        v = [r[k] for r in per_seed if r[k] is not None]
        return (round(float(np.mean(v)), 2), round(float(np.std(v)), 2), len(v)) if v else None

    keys = [k for k in per_seed[0] if k != "seed"]
    return {"metric": key, "pretrain_seconds": pre_seconds,
            "pretrain_epochs": int(pre[-1]["epoch"]), "per_seed": per_seed,
            "mean_std_n": {k: agg(k) for k in keys}}


def plot(out_root: Path, seeds, dest: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"scratch": "#d1495b", "finetune": "#2e86ab", "freezed": "#66a182"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for c in CONDITIONS:
        for i, s in enumerate(seeds):
            rows = read_metrics(out_root / f"{c}_s{s}" / "metrics.csv")
            x = [r["train_seconds"] / 60 for r in rows]
            for ax, key in zip(axes, ("fid", "kid")):
                ax.plot(x, [r[key] for r in rows], color=colors[c], alpha=0.85, lw=1.6,
                        label=c if i == 0 else None)
    for ax, key in zip(axes, ("FID", "KID")):
        ax.set_xlabel("training time on target classes (CPU minutes)")
        ax.set_ylabel(f"{key} on held-out target images (lower = better)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Transfer learning vs training from scratch (Stage-I 32px, 20 unseen classes)")
    fig.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=130)
    print(f"saved plot {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_config", default="configs/flowers_stage1.yaml")
    ap.add_argument("--source_ckpt", default="outputs/stage1_source/checkpoints/last.pt")
    ap.add_argument("--source_metrics", default="outputs/stage1_source/metrics.csv")
    ap.add_argument("--out_root", default="outputs/transfer")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--freeze_d", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--summarise_only", action="store_true")
    ap.add_argument("--skip_done", action="store_true",
                    help="skip runs whose metrics.csv already reached the final epoch (resume)")
    ap.add_argument("--no_summary", action="store_true",
                    help="only train (e.g. a single long scratch run in its own --out_root)")
    args = ap.parse_args()
    out_root = Path(args.out_root)

    if not args.summarise_only:
        base = load_config(args.base_config)
        for s in args.seeds:
            for c in args.conditions:
                cfg = dict(base, split="target_train", eval_split="target_test", seed=s,
                           epochs=args.epochs, eval_every=args.eval_every, log_every=0,
                           out_dir=str(out_root / f"{c}_s{s}"),
                           init_from=None if c == "scratch" else args.source_ckpt,
                           freeze_d=args.freeze_d if c == "freezed" else 0)
                done = Path(cfg["out_dir"]) / "metrics.csv"
                if args.skip_done and done.exists() and \
                        any(int(r["epoch"]) == args.epochs for r in read_metrics(done)):
                    print(f"\n===== {c} seed {s}: already complete, skipped =====")
                    continue
                print(f"\n===== {c} seed {s} =====")
                train(cfg)

    if args.no_summary:
        return

    summary = {k: summarise(out_root, Path(args.source_metrics), args.seeds, k) for k in ("fid", "kid")}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["fid"]["mean_std_n"], indent=2))
    plot(out_root, args.seeds, Path("assets/transfer_fid_curves.png"))


if __name__ == "__main__":
    main()
