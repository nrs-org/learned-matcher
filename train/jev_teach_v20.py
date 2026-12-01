"""Targeted Jev v2.2 teacher pass on live `musiclib.db` failure zones.

Samples live `derived_from` (heuristic) pairs & megacluster pairs stratified
specifically on the 4 failure modes v19 bombed on:
  1. `same_script_diff`: core_exact == 0, same script (桜風花 vs 風花, Snow vs Snow Fragment)
  2. `cross_script_diff`: core_exact == 0, cross-script (掌の世界 vs Chase The World vs 透明だった世界/曾经透明的世界)
  3. `homonym_cross_artist`: exact core, disjoint artists, no cover marker (Life, Blue, Opening)
  4. `undirected_derived`: existing `slot_child`-only heuristic relates (direction supervision)

Enforces a hard `--budget-usd` cap (default $3.50) and strictly excludes all
`held_out_entities.json` entries. Uses `rhai/jev/track_v22.json` and caches every
call on disk so no pair is ever paid for twice.

Usage:
    # Preview candidate counts & estimated cost (no API calls):
    uv run python jev_teach_v20.py --dry-run
    # Run budgeted pass (default $3.50 cap, ~25k-30k calls):
    uv run python jev_teach_v20.py --budget-usd 3.50 --max-pairs 25000
"""

import argparse
import json
import random
import sqlite3
from collections import Counter
from pathlib import Path

import features as F
import jev_client as JC
import translit as T
from export_v20_data import format_track_card, load_held_out, split_bucket
from paths import DATA

DEFAULT_DB = Path.home() / ".local/share/musiclib-rs/musiclib.db"
V20_DIR = DATA / "learned-matcher/v20"
PROMPT_V22 = Path(__file__).resolve().parent.parent / "rhai/jev/track_v22.json"


def sample_failure_zone_pairs(db_path: Path, held_eids: set, max_pairs: int, seed: int):
    rng = random.Random(seed)
    lib = F.Library(str(db_path))
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)

    strata = {
        "same_script_diff": [],
        "cross_script_diff": [],
        "homonym_cross_artist": [],
        "undirected_exact": [],
    }
    seen = set()
    rows = con.execute(
        """SELECT entry_a, entry_b, confidence, extra
           FROM entry_relation
           WHERE enabled = 1 AND kind = 'derived_from' AND origin = 'heuristic'"""
    ).fetchall()
    rng.shuffle(rows)

    for a, b, conf, extra in rows:
        if a in held_eids or b in held_eids:
            continue
        if lib.type_of.get(a) != "track" or lib.type_of.get(b) != "track":
            continue
        k = (min(a, b), max(a, b))
        if k in seen:
            continue
        seen.add(k)
        va = lib.view(lib.entry_pairs.get(a, []), "track")
        vb = lib.view(lib.entry_pairs.get(b, []), "track")
        if not va.names or not vb.names:
            continue

        na = [n for _, n in va.names]
        nb = [n for _, n in vb.names]
        ca = {F.core_title(x) for x in na} - {""}
        cb = {F.core_title(x) for x in nb} - {""}
        core_exact = bool(ca & cb)
        cjk_a = any(F.CJK.search(x) for x in na)
        cjk_b = any(F.CJK.search(x) for x in nb)
        ma, _ = F.markers(na)
        mb, _ = F.markers(nb)
        d = {}
        try:
            j = json.loads(extra) if extra else {}
            if isinstance(j, dict):
                d = j
        except Exception:
            pass
        is_slot = ("slot_child" in d) and ("derived_entry" not in d)

        if not core_exact:
            if cjk_a != cjk_b:
                strata["cross_script_diff"].append((a, b, "cross_script_diff"))
            else:
                strata["same_script_diff"].append((a, b, "same_script_diff"))
        else:
            artists_disjoint = bool(va.artists and vb.artists and not (va.artists & vb.artists))
            no_cover_marker = "cover" not in (ma | mb)
            if artists_disjoint and no_cover_marker:
                strata["homonym_cross_artist"].append((a, b, "homonym_cross_artist"))
            elif is_slot:
                strata["undirected_exact"].append((a, b, "undirected_exact"))

    # Balanced allocation across strata up to max_pairs
    quotas = {
        "same_script_diff": int(max_pairs * 0.35),
        "cross_script_diff": int(max_pairs * 0.30),
        "homonym_cross_artist": int(max_pairs * 0.20),
        "undirected_exact": int(max_pairs * 0.15),
    }
    picked = []
    for name, items in strata.items():
        rng.shuffle(items)
        picked.extend(items[:quotas[name]])
    rng.shuffle(picked)
    return lib, picked, {k: len(v) for k, v in strata.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--v20-dir", default=str(V20_DIR))
    ap.add_argument("--out", default=str(V20_DIR / "jev_v22_labels.jsonl"))
    ap.add_argument("--max-pairs", type=int, default=25000)
    ap.add_argument("--budget-usd", type=float, default=3.50)
    ap.add_argument("--min-conf", type=float, default=0.88)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=250)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    v20 = Path(args.v20_dir)
    held_eids, _ = load_held_out(v20)
    lib, picked, avail = sample_failure_zone_pairs(Path(args.db), held_eids, args.max_pairs, args.seed)
    print("Available failure-zone pairs:", avail)
    print("Selected by stratum:", dict(Counter(s for _, _, s in picked)))
    est_cost = len(picked) * 2300 * JC.PRICE_PER_INPUT_TOKEN
    print(f"Total selected: {len(picked)} pairs | estimated uncached cost: ~${est_cost:.2f} (hard cap: ${args.budget_usd:.2f})")
    if args.dry_run:
        return

    q_v22 = json.loads(PROMPT_V22.read_text())
    import os
    if not os.environ.get("SSL_CERT_FILE") and Path("/etc/ssl/certs/ca-certificates.crt").exists():
        os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"
    if not os.environ.get("TYPESAFE_API_KEY"):
        for env_p in [
            Path(__file__).resolve().parent.parent / ".env",
            Path(__file__).resolve().parent.parent.parent / "musiclib-rs/.env",
        ]:
            if env_p.exists():
                for line in env_p.read_text().splitlines():
                    if line.startswith("TYPESAFE_API_KEY="):
                        os.environ["TYPESAFE_API_KEY"] = line.split("=", 1)[1].strip().strip('"')
                        break
    jev = JC.Jev(concurrency=args.concurrency)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = Counter()
    errors = 0
    with out_path.open("w") as f:
        for i in range(0, len(picked), args.chunk_size):
            if jev.cost() >= args.budget_usd:
                print(f"Reached budget cap ${jev.cost():.3f} >= ${args.budget_usd:.2f}; stopping cleanly.")
                break
            chunk = picked[i:i + args.chunk_size]
            bodies = []
            meta = []
            for a, b, stratum in chunk:
                pa, pb = lib.entry_pairs.get(a, []), lib.entry_pairs.get(b, [])
                va_j = JC.build_view(lib, pa, "track")
                vb_j = JC.build_view(lib, pb, "track")
                bodies.append({"state": {"a": va_j, "b": vb_j}, "model": JC.MODEL, "questions": q_v22})
                meta.append((a, b, stratum, pa, pb))

            from concurrent.futures import ThreadPoolExecutor

            def call_one(body):
                try:
                    return jev._post(body)
                except Exception as e:
                    return {"error": str(e)}

            with ThreadPoolExecutor(args.concurrency) as ex:
                resps = list(ex.map(call_one, bodies))

            for (a, b, stratum, pa, pb), resp in zip(meta, resps):
                if not isinstance(resp, dict) or "error" in resp:
                    errors += 1
                    continue
                ans = resp.get("answers", {})
                ident = ans.get("identity", {})
                choice = ident.get("choice")
                conf = float(ident.get("confidence", 0.0))
                if choice not in ("same_identity", "derived", "sibling", "unrelated") or conf < args.min_conf:
                    continue
                va = lib.view(pa, "track")
                vb = lib.view(pb, "track")
                ca = format_track_card([n for _, n in va.names], sorted(va.artist_names), [d / 1000.0 for d in va.durations], sorted(va.years), va.video_only)
                cb = format_track_card([n for _, n in vb.names], sorted(vb.artist_names), [d / 1000.0 for d in vb.durations], sorted(vb.years), vb.video_only)
                label = {"same_identity": "same", "derived": "related", "sibling": "sibling", "unrelated": "unrelated"}[choice]
                kind = ans.get("kind", {}).get("choice", "")
                if kind in ("not_applicable", "alt_version", None):
                    kind = "other" if label in ("related", "sibling") else ""
                direction = ans.get("direction", {}).get("choice", "")
                derived = {"a_is_original": "b", "b_is_original": "a"}.get(direction, "neither")
                rec = {
                    "text_a": ca,
                    "text_b": cb,
                    "title_a": va.names[0][1] if va.names else "",
                    "title_b": vb.names[0][1] if vb.names else "",
                    "label": label,
                    "derived": derived if label == "related" else "neither",
                    "kind": kind if label in ("related", "sibling") else "",
                    "tier": f"jev_v22_{stratum}",
                    "split": "dev" if (split_bucket(f"eid-{a}") == "dev" or split_bucket(f"eid-{b}") == "dev") else "train",
                    "weight": 1.4,
                    "confidence": conf,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept[(stratum, label)] += 1
            f.flush()
            done = min(i + args.chunk_size, len(picked))
            print(f"  [{done}/{len(picked)}] calls={jev.calls} cache={jev.cache_hits} err={errors} cost=${jev.cost():.3f} kept={sum(kept.values())}")

    print(f"\nDone. Wrote {sum(kept.values())} high-conf rows -> {out_path} (spend: ${jev.cost():.3f})")
    for k, v in sorted(kept.items()):
        print(f"  {k[0]:24s} {k[1]:12s}: {v}")


if __name__ == "__main__":
    main()
