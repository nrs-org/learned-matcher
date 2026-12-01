"""Train Softmatch v20 GBDT (Stage-1 fast cascade head + relation heads).

Key differences from v19:
  1. Drops all 128 raw embedding coordinates (`d0..d63`, `p0..p63` — 59.8% of v19 splits)
     so trees cannot memorize embedding neighborhoods.
  2. Adds the 13 deterministic transliteration, dual-title, and "alarming diff" features
     from `translit.py` / `translit.rs` (`translit_exact`, `katakana_phonetic_exact`,
     `dual_segment_exact`, `exact_core_any`, `title_regime`, `unmatched_tok_max`,
     `unmatched_kanji_max`, `is_strict_substring`, `token_order_inverted`,
     `core_edit_dist`, `core_edit_ratio`, `artist_conflict`).
  3. Calibrates 98%-precision thresholds for BOTH `MERGE` (per type) AND `RELATE` (tracks).

Usage:
    uv run python train_v20.py --name v20
"""

import argparse
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import features as F
import translit as T
from paths import DATA
from policy import CLASSES

OUT = DATA / "learned-matcher"
META = {"tier", "type", "label", "kind", "derived", "split", "entry_a", "entry_b", "why", "item_id", "weight", "stratum", "batch"}
RAW_EMB_RE = re.compile(r"^[dp]\d+$")


def threshold_at_precision(y, s, target=0.98):
    order = np.argsort(-s)
    yt = y[order]
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, len(yt) + 1)
    ok = np.where(prec >= target)[0]
    if not len(ok):
        return 1.0, 0.0
    idx = ok.max()
    return float(s[order[idx]]), float(tp[idx] / max(yt.sum(), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v20")
    ap.add_argument("--features-parquet", default=str(OUT / "train_features.parquet"))
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--min-data", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--merge-precision", type=float, default=0.98)
    ap.add_argument("--merge-precision-artist", type=float, default=0.99)
    ap.add_argument("--relate-precision", type=float, default=0.98)
    args = ap.parse_args()

    df = pd.read_parquet(args.features_parquet)
    # Drop raw embedding dims d0..63, p0..63, originality features, and signed features
    feats = [
        c for c in df.columns
        if c not in META
        and not c.startswith("s_")
        and "orig" not in c
        and not RAW_EMB_RE.match(c)
    ]
    print(f"Training {args.name} on {len(df):,} rows with {len(feats)} features (0 raw d/p dims)")
    y = df["label"].map(CLASSES.index).to_numpy()

    counts = df.groupby(["type", "label"]).size()
    w = df.apply(lambda r: 1.0 / np.sqrt(counts[(r["type"], r["label"])]), axis=1).to_numpy()
    w = w / w.mean()

    tr = (df["split"] == "train").to_numpy()
    dv = (df["split"] == "dev").to_numpy()
    params = dict(
        objective="multiclass",
        num_class=len(CLASSES),
        learning_rate=args.lr,
        num_leaves=args.leaves,
        min_data_in_leaf=args.min_data,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=2.0,
        verbose=-1,
        num_threads=12,
    )
    dtr = lgb.Dataset(df.loc[tr, feats], y[tr], weight=w[tr])
    ddv = lgb.Dataset(df.loc[dv, feats], y[dv], weight=w[dv], reference=dtr)
    model = lgb.train(params, dtr, args.rounds, valid_sets=[ddv], callbacks=[lgb.early_stopping(50, verbose=False)])
    print(f"best iteration {model.best_iteration}; dev weighted multi_logloss {model.best_score['valid_0']['multi_logloss']:.5f}")

    P = model.predict(df.loc[dv, feats], num_iteration=model.best_iteration)
    dev = df.loc[dv, ["type", "tier", "label", "entry_a", "entry_b", "why"]].copy()
    dev[[f"p_{c}" for c in CLASSES]] = P

    thresholds = {}
    relate_thresholds = {}
    report = {"name": args.name, "features": feats, "best_iteration": model.best_iteration, "dev": {}}
    for typ, part in dev.groupby("type"):
        ys = (part.label == "same").to_numpy()
        yr = (part.label == "related").to_numpy()
        ap_s = float(average_precision_score(ys, part.p_same)) if ys.any() else float("nan")
        ap_r = float(average_precision_score(yr, part.p_related)) if yr.any() else float("nan")

        cal = part
        if typ == "artist":
            cal = part[part.tier == "jev"]
        elif typ != "track":
            cal = part[part.tier.isin(["probe", "probe_neg", "jev"])]
        target = args.merge_precision_artist if typ == "artist" else args.merge_precision
        t_m, r_m = threshold_at_precision((cal.label == "same").to_numpy().astype(int), cal.p_same.to_numpy(), target)
        thresholds[typ] = t_m

        if typ == "track":
            t_r, r_r = threshold_at_precision(yr.astype(int), part.p_related.to_numpy(), args.relate_precision)
            relate_thresholds[typ] = t_r
        else:
            t_r, r_r = 1.0, 0.0

        report["dev"][typ] = {
            "n": len(part), "ap_same": ap_s, "ap_related": ap_r,
            "merge_t": t_m, "merge_recall_at_p": r_m,
            "relate_t": t_r, "relate_recall_at_p": r_r,
        }
        print(f"  {typ:14s} n={len(part):6d} AP_same={ap_s:.3f} AP_rel={ap_r:.3f} | T_merge={t_m:.3f} (R={r_m:.3f}) | T_rel={t_r:.3f} (R={r_r:.3f})")

    imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("\nTop 20 features by gain:\n" + imp.head(20).round(0).to_string())

    out = OUT / "models" / args.name
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "model.txt"), num_iteration=model.best_iteration)
    (out / "thresholds.json").write_text(json.dumps({"merge": thresholds, "relate": relate_thresholds}, indent=2))
    (out / "dev_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
