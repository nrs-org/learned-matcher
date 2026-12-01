"""Compare a softmatch MUSICLIB_MATCH_CSV run against the strictly held-out
manual/cleanup ground truth in `held_out_eval.jsonl`.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from paths import DATA

DEFAULT_HELD = DATA / "learned-matcher/v20/held_out_eval.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--held", default=str(DEFAULT_HELD))
    args = ap.parse_args()

    # Read best verdict per unordered pair from CSV
    # Priority: identity merge/defer/distinct; edition relate/defer/distinct
    by_pair_id = {}
    by_pair_ed = {}
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            a, b = int(r["entry_a"]), int(r["entry_b"])
            k = (min(a, b), max(a, b))
            ph = r["phase"]
            if ph == "edition":
                by_pair_ed[k] = r
            else:
                by_pair_id[k] = r

    items = [json.loads(l) for l in Path(args.held).read_text().splitlines() if l.strip()]
    print(f"Loaded {len(items)} held-out items; CSV has {len(by_pair_id)} identity + {len(by_pair_ed)} edition pairs")

    # Collapse multiple rows for the same pair (e.g. a manual same_identity + different_song,
    # or a disabled same_identity alongside an enabled derived_from).
    labels_by_pair = {}
    meta_by_pair = {}
    for it in items:
        a, b = int(it["entry_a"]), int(it["entry_b"])
        k = (min(a, b), max(a, b))
        labels_by_pair.setdefault(k, set()).add(it["label"])
        meta_by_pair[k] = it

    # Track precision & recall for auto-MERGE and auto-RELATE
    merge_tp = merge_fp = merge_fn = merge_defer = 0
    rel_tp = rel_fp = rel_fn = rel_defer = 0
    scored = 0
    errors = []

    for k, lbls in sorted(labels_by_pair.items()):
        it = meta_by_pair[k]
        a, b = k
        rid = by_pair_id.get(k)
        red = by_pair_ed.get(k)
        if rid is None and red is None:
            continue
        scored += 1
        vid = rid["verdict"] if rid else "distinct"
        ved = red["verdict"] if red else "distinct"

        # Ground truth compatibility:
        # - MERGE is right if `same` is in lbls; wrong if `not_same`/`unrelated`/`related` (and not `same`)
        # - RELATE is right if `related` is in lbls (or only `not_same` on a cover/version, which isn't a relate negative);
        #   wrong if `unrelated`/`not_related`/`same` (and not `related`)
        if vid == "merge":
            if "same" in lbls:
                merge_tp += 1
            elif lbls & {"not_same", "unrelated", "related"}:
                merge_fp += 1
                errors.append(("MERGE_FP", sorted(lbls), it["type"], a, b, it["title_a"], it["title_b"], rid["confidence"], rid["reason"]))
        elif "same" in lbls and "unrelated" not in lbls:
            if vid == "defer":
                merge_defer += 1
            else:
                merge_fn += 1

        if ved == "relate":
            if "related" in lbls:
                rel_tp += 1
            elif lbls & {"unrelated", "not_related", "same"}:
                rel_fp += 1
                errors.append(("RELATE_FP", sorted(lbls), it["type"], a, b, it["title_a"], it["title_b"], red["confidence"], red["reason"]))
        elif "related" in lbls:
            if ved == "defer" or vid == "defer":
                rel_defer += 1
            else:
                rel_fn += 1

    print(f"\nHeld-out pairs scored by softmatch: {scored} / {len(items)}")
    m_prec = merge_tp / max(merge_tp + merge_fp, 1)
    r_prec = rel_tp / max(rel_tp + rel_fp, 1)
    print(f"  Auto-MERGE : TP={merge_tp} FP={merge_fp} (P={m_prec:.3f}) | DEFER={merge_defer} FN={merge_fn}")
    print(f"  Auto-RELATE: TP={rel_tp} FP={rel_fp} (P={r_prec:.3f}) | DEFER={rel_defer} FN={rel_fn}")
    if errors:
        print(f"\n--- FALSE POSITIVES ({len(errors)}) ---")
        for e in errors:
            print(" ", e)


if __name__ == "__main__":
    main()
