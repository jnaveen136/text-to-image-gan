"""
Step 5 - the whole experiment with one command (~20 min on a 4-core CPU,
after `python prepare_data.py`).

  A. Pretrain the 2-stage GAN on the 82 SOURCE classes
     (Stage-I 16px, then Stage-II 16->32 with Stage-I frozen).
  B. Score it on HELD-OUT source images: Stage-I alone (upsampled) vs Stage-I+II.
  C. Transfer learning on 20 UNSEEN target classes, 2 seeds, Stage-I:
       scratch  : random weights
       finetune : start from the pretrained Stage-I (G and D) of step A, train every layer
     Same epochs for both; FID on held-out target images during training.
     -> how many training seconds does each need to reach a given FID?

    python run_all.py            # full run, writes results/ and assets/
    python run_all.py --smoke    # 1-minute check that everything runs (numbers meaningless)
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

import figures
import train as T
from evaluate import Evaluator, clip_score

FULL = dict(src_e1=20, src_e2=6, tgt_epochs=60, eval_every=15, seeds=[0, 1], n=None)
SMOKE = dict(src_e1=1, src_e2=1, tgt_epochs=2, eval_every=1, seeds=[0], n=128)


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def first_time_at_or_below(history, fid):
    """Training seconds of the first evaluation with FID <= fid (None if never reached)."""
    hits = [r["train_s"] for r in history if r["fid"] <= fid]
    return min(hits) if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = SMOKE if args.smoke else FULL
    out = Path("results_smoke" if args.smoke else "results")
    assets = out / "assets" if args.smoke else Path("assets")
    for d in (out, assets, Path("runs")):
        d.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log = lambda *a: print(*a, flush=True)

    data = torch.load(T.DATA)
    split = {k: T.load_split(k, data) for k in ("source_train", "source_test", "target_train", "target_test")}
    if args.smoke:                                     # tiny subsets, just to exercise the code
        pick = lambda d: torch.linspace(0, len(d["img32"]) - 1, cfg["n"]).long().tolist()
        split = {k: {f: [v[i] for i in pick(d)] if isinstance(v, list) else v[pick(d)]
                     for f, v in d.items()} for k, d in split.items()}
    for k, v in split.items():
        log(f"{k:13s}: {len(v['img32'])} images")
    results = {"config": cfg, "sizes": {k: len(v["img32"]) for k, v in split.items()}}

    # ---------------- A. pretraining on the source classes ----------------
    log(f"\n[A] pretraining on source classes: Stage-I {cfg['src_e1']} ep, then Stage-II {cfg['src_e2']} ep")
    src = T.train_pipeline(split["source_train"], cfg["src_e1"], cfg["src_e2"], seed=0, log=log)
    torch.save(src["state"], "runs/source.pt")
    results["pretrain_seconds"] = src["train_s"]
    log(f"    training seconds: {src['train_s']}")

    # ---------------- B. held-out evaluation: Stage-I vs Stage-I+II ----------------
    log("\n[B] held-out source evaluation (FID / diversity / CLIP score) ...")
    ev = Evaluator(split["source_test"])
    comp = {}
    shuffled = ev.text[torch.randperm(len(ev.text), generator=torch.Generator().manual_seed(0))]
    for name, s in {"stage1_upsampled": T.stage1_sampler(src["G1"]),
                    "stage1+stage2": T.pipeline_sampler(src["G1"], src["G2"])}.items():
        fake = ev.generate(s)
        comp[name] = {**ev(s), "clip_score": clip_score(fake, ev.text),
                      "clip_score_shuffled_captions": clip_score(fake, shuffled)}   # text-alignment check
        log(f"    {name:17s} {comp[name]}")
    comp["real_own_captions_clip"] = clip_score(split["source_test"]["img32"], ev.text)
    comp["real_shuffled_captions_clip"] = clip_score(split["source_test"]["img32"], shuffled)
    comp["real_diversity"] = round(ev.real_div, 4)
    results["source_comparison"] = comp
    log(f"    real images CLIP score: own captions {comp['real_own_captions_clip']}, "
        f"shuffled captions {comp['real_shuffled_captions_clip']}")

    # ---------------- C. transfer learning: scratch vs finetune (Stage-I) ----------------
    log(f"\n[C] transfer to {results['sizes']['target_train']} images of 20 unseen classes, "
        f"{cfg['tgt_epochs']} epochs each")
    ev_t = Evaluator(split["target_test"])
    runs, models = {}, {}
    for seed in cfg["seeds"]:
        for cond in ("scratch", "finetune"):
            log(f"  -- {cond}, seed {seed}")
            G1, _, hist, _ = T.train_stage1(split["target_train"], cfg["tgt_epochs"], seed,
                                            init=src["state"] if cond == "finetune" else None,
                                            evaluator=ev_t, eval_every=cfg["eval_every"], log=log)
            runs[f"{cond}_s{seed}"], models[f"{cond}_s{seed}"] = hist, G1
            write_csv(hist, out / f"transfer_{cond}_s{seed}.csv")

    P = src["train_s"]["stage1"]                       # cost of pretraining what is transferred
    per_seed = []
    for seed in cfg["seeds"]:
        sc, ft = runs[f"scratch_s{seed}"], runs[f"finetune_s{seed}"]
        best = min(sc, key=lambda r: r["fid"])
        row = {"seed": seed,
               "scratch_best_fid": best["fid"], "scratch_seconds_to_best": best["train_s"],
               "scratch_total_seconds": sc[-1]["train_s"],
               "finetune_fid_before_training": ft[0]["fid"],
               "finetune_best_fid": min(r["fid"] for r in ft),
               "finetune_seconds_to_scratch_best": first_time_at_or_below(ft, best["fid"]),
               "scratch_seconds_to_finetune_start_fid": first_time_at_or_below(sc, ft[0]["fid"])}
        t_ft, t_sc = row["finetune_seconds_to_scratch_best"], best["train_s"]
        if t_ft is not None and t_sc > 0:
            row["saving_excl_pretraining_pct"] = round(100 * (1 - t_ft / t_sc), 1)
            row["saving_incl_pretraining_pct"] = round(100 * (1 - (P + t_ft) / t_sc), 1)
            # amortised over N new tasks: 1 - (P/N + t_ft) / t_sc >= 0.6
            denom = 0.4 * t_sc - t_ft
            row["new_tasks_for_60pct_saving_incl_pretraining"] = int(-(-P // denom)) if denom > 0 else None
        per_seed.append(row)
        log(f"    seed {seed}: {row}")
    results["transfer"] = {"pretraining_seconds_stage1": P, "per_seed": per_seed}
    results["wall_clock_seconds"] = round(time.time() - t_start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "transfer_histories.json").write_text(json.dumps(runs, indent=1))

    figures.make_all(runs, src, models, split, out=str(assets))
    log(f"\nDone in {results['wall_clock_seconds']:.0f}s (wall clock). Results in {out}/results.json")


if __name__ == "__main__":
    main()
