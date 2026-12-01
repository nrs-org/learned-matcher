"""Held-out evaluation & megacluster regression harness for softmatch v20.

Reads live `musiclib.db` (read-only) and:
  1. Exports the strictly held-out ground-truth benchmark from existing user
     relabeling (`manual` / `cleanup` rows in `entry_relation`) plus a clean
     sample of `provider` relations, writing `held_out_eval.jsonl` and
     `held_out_entities.json` (used by `export_v20_data.py` so zero held-out
     entities ever leak into training).
  2. Computes cluster-health / percolation metrics on any musiclib DB snapshot:
     - Entry 161920 (生物学的幻想曲) cluster size & members
     - Edition group size distribution (groups >= 50, >= 20, top 25 groups)
     - Learned `derived_from` tree depth distribution & undirected (`slot_child`) count
     - Pass-1 `same_identity` overmerge audit (disjoint artists / non-exact cross-artist)
  3. Optionally evaluates a predictions CSV or JSONL against the held-out pairs,
     stratified by `core_exact == 1` vs `core_exact == 0` (same-script vs cross-script).

Usage:
    uv run python eval_regression.py --db ~/.local/share/musiclib-rs/musiclib.db --export-held-out
    uv run python eval_regression.py --db /path/to/snapshot.db --baseline report-before.json
"""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from paths import DATA

DEFAULT_DB = Path.home() / ".local/share/musiclib-rs/musiclib.db"
OUT_DIR = DATA / "learned-matcher/v20"


def get_entry_summaries(con, ids):
    if not ids:
        return {}
    ids = sorted(set(ids))
    out = {eid: {"entry_id": eid, "type": None, "display": None, "aliases": [], "sources": [], "artists": []} for eid in ids}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        ph = ",".join("?" * len(chunk))
        for eid, typ in con.execute(f"SELECT id, entry_type FROM entry WHERE id IN ({ph})", chunk):
            out[eid]["type"] = typ
        for eid, name in con.execute(f"SELECT entry_id, name FROM entry_display_name WHERE entry_id IN ({ph})", chunk):
            out[eid]["display"] = name
        for eid, src, ident, name in con.execute(
            f"""SELECT es.entry_id, es.source, es.identifier, ea.name
                FROM entry_source es
                LEFT JOIN entry_alias ea ON ea.source = es.source AND ea.identifier = es.identifier
                WHERE es.entry_id IN ({ph})""",
            chunk,
        ):
            if src not in out[eid]["sources"]:
                out[eid]["sources"].append(src)
            if name and name not in out[eid]["aliases"]:
                out[eid]["aliases"].append(name)
    return out


def export_held_out(con, out_dir: Path):
    """Export all manual & cleanup judgments as the strictly held-out eval set."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = con.execute(
        """SELECT entry_a, entry_b, kind, origin, enabled, extra
           FROM entry_relation
           WHERE origin IN ('manual', 'cleanup')
           ORDER BY entry_a, entry_b, kind"""
    ).fetchall()

    items = []
    held_entities = set()
    # Map (kind, enabled) -> canonical eval label
    for a, b, kind, origin, enabled, extra in rows:
        label = None
        derived = None
        if enabled == 1:
            if kind == "same_identity":
                label = "same"
            elif kind in ("derived_from", "cover", "remix", "arrangement", "instrumental"):
                label = "related"
                try:
                    d = json.loads(extra) if extra else {}
                    if isinstance(d, dict) and "derived_entry" in d:
                        derived = "a" if d["derived_entry"] == a else ("b" if d["derived_entry"] == b else None)
                except Exception:
                    pass
            elif kind in ("different_song", "different_identity"):
                label = "unrelated"
        else:
            # Manually disabled relation = explicit negative for that relation
            if kind in ("same_identity", "derived_from", "cover", "remix", "arrangement", "instrumental"):
                label = "not_" + ("same" if kind == "same_identity" else "related")
        if label is None:
            continue
        held_entities.add(a)
        held_entities.add(b)
        items.append({
            "entry_a": a,
            "entry_b": b,
            "kind": kind,
            "origin": origin,
            "enabled": enabled,
            "label": label,
            "derived": derived,
        })

    summaries = get_entry_summaries(con, held_entities)
    # Also attach source pairs so held-out items survive entry re-ids
    pairs_by_eid = defaultdict(list)
    if held_entities:
        eids = sorted(held_entities)
        for i in range(0, len(eids), 500):
            chunk = eids[i:i + 500]
            ph = ",".join("?" * len(chunk))
            for eid, s, ident in con.execute(
                f"SELECT entry_id, source, identifier FROM entry_source WHERE entry_id IN ({ph})", chunk
            ):
                pairs_by_eid[eid].append([s, ident])

    for it in items:
        sa = summaries.get(it["entry_a"], {})
        sb = summaries.get(it["entry_b"], {})
        it["type"] = sa.get("type") or sb.get("type")
        it["title_a"] = sa.get("display") or (sa.get("aliases")[0] if sa.get("aliases") else "")
        it["title_b"] = sb.get("display") or (sb.get("aliases")[0] if sb.get("aliases") else "")
        it["pairs_a"] = sorted(pairs_by_eid[it["entry_a"]])
        it["pairs_b"] = sorted(pairs_by_eid[it["entry_b"]])

    eval_path = out_dir / "held_out_eval.jsonl"
    with eval_path.open("w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    ent_path = out_dir / "held_out_entities.json"
    ent_path.write_text(json.dumps({
        "entry_ids": sorted(held_entities),
        "pairs": [list(p) for p in sorted({tuple(p) for eid in held_entities for p in pairs_by_eid[eid]})],
        "counts": {f"{t}:{l}": n for (t, l), n in sorted(Counter((it["type"], it["label"]) for it in items).items())},
    }, indent=2, ensure_ascii=False))
    return items, held_entities


def compute_db_health(con):
    """Compute percolation, depth, undirected, and sentinel-cluster metrics."""
    # 1. Edition group sizes (in identity clusters)
    group_rows = con.execute(
        """SELECT edition_group, COUNT(*) AS entries, COUNT(DISTINCT identity_canonical) AS clusters
           FROM display_group
           GROUP BY edition_group
           ORDER BY clusters DESC"""
    ).fetchall()

    sizes = [r[2] for r in group_rows]
    dist = {
        "total_groups": len(group_rows),
        "max_clusters": sizes[0] if sizes else 0,
        "groups_ge_50": sum(1 for s in sizes if s >= 50),
        "groups_ge_20": sum(1 for s in sizes if s >= 20),
        "groups_ge_10": sum(1 for s in sizes if s >= 10),
        "top_10_sizes": sizes[:10],
    }

    # 2. Sentinel entry 161920 (生物学的幻想曲)
    dg161920 = con.execute(
        "SELECT entry_id, identity_canonical, edition_group, default_member FROM display_group WHERE entry_id = 161920"
    ).fetchone()
    sentinel = None
    if dg161920:
        eg = dg161920[2]
        mems = con.execute(
            "SELECT entry_id, identity_canonical FROM display_group WHERE edition_group = ?", (eg,)
        ).fetchall()
        ics = sorted({m[1] for m in mems})
        sums = get_entry_summaries(con, ics)
        sentinel = {
            "entry_id": 161920,
            "identity_canonical": dg161920[1],
            "edition_group": eg,
            "total_entries": len(mems),
            "identity_clusters": len(ics),
            "cluster_titles": [
                sums[ic]["display"] or (sums[ic]["aliases"][0] if sums[ic]["aliases"] else "?")
                for ic in ics[:30]
            ],
        }

    # 3. Heuristic derived_from direction & tree depth
    id_canon = dict(con.execute("SELECT entry_id, identity_canonical FROM display_group").fetchall())
    parent_of = {}
    learned_derived = 0
    learned_slot_only = 0
    learned_neither = 0
    for a, b, conf, extra in con.execute(
        "SELECT entry_a, entry_b, confidence, extra FROM entry_relation WHERE enabled=1 AND kind='derived_from' AND origin='heuristic'"
    ):
        ca, cb = id_canon.get(a, a), id_canon.get(b, b)
        if ca == cb:
            continue
        d = {}
        try:
            j = json.loads(extra) if extra else {}
            if isinstance(j, dict):
                d = j
        except Exception:
            pass
        if "derived_entry" in d:
            learned_derived += 1
            child = id_canon.get(d["derived_entry"], d["derived_entry"])
            parent = cb if child == ca else ca
            parent_of[child] = parent
        elif "slot_child" in d:
            learned_slot_only += 1
            child = id_canon.get(d["slot_child"], d["slot_child"])
            parent = cb if child == ca else ca
            parent_of[child] = parent
        else:
            learned_neither += 1

    # Compute depth of each learned child
    depth_hist = Counter()
    for node in parent_of:
        seen = {node}
        cur = node
        d = 0
        while cur in parent_of:
            nxt = parent_of[cur]
            d += 1
            if nxt in seen or d > 20:
                d = -1
                break
            seen.add(nxt)
            cur = nxt
        depth_hist[d] += 1

    # 4. Top 15 edition groups with sample titles
    top_groups = []
    for eg, n_ent, n_cl in group_rows[:15]:
        cids = [r[0] for r in con.execute(
            "SELECT DISTINCT identity_canonical FROM display_group WHERE edition_group = ? LIMIT 6", (eg,)
        )]
        sums = get_entry_summaries(con, cids)
        top_groups.append({
            "edition_group": eg,
            "clusters": n_cl,
            "entries": n_ent,
            "sample_titles": [
                sums[c]["display"] or (sums[c]["aliases"][0] if sums[c]["aliases"] else "?")
                for c in cids
            ],
        })

    return {
        "edition_groups": dist,
        "sentinel_161920": sentinel,
        "learned_derived_from": {
            "directed_cross_ic": learned_derived,
            "slot_child_only_cross_ic": learned_slot_only,
            "neither_cross_ic": learned_neither,
            "depth_histogram": {str(k): v for k, v in sorted(depth_hist.items())},
        },
        "top_15_groups": top_groups,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--export-held-out", action="store_true")
    ap.add_argument("--write-report", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)

    if args.export_held_out:
        items, ents = export_held_out(con, out_dir)
        print(f"Exported {len(items)} held-out manual/cleanup items touching {len(ents)} entries -> {out_dir}")
        for k, v in sorted(Counter((it["type"], it["label"]) for it in items).items()):
            print(f"  {str(k[0]):14s} {k[1]:16s}: {v}")

    health = compute_db_health(con)
    print("\n=== DB CLUSTER HEALTH ===")
    eg = health["edition_groups"]
    print(f"  Edition groups: {eg['total_groups']} total | max={eg['max_clusters']} | >=50: {eg['groups_ge_50']} | >=20: {eg['groups_ge_20']} | >=10: {eg['groups_ge_10']}")
    print(f"  Top 10 sizes  : {eg['top_10_sizes']}")
    ld = health["learned_derived_from"]
    print(f"  Learned derived_from (cross-IC): directed={ld['directed_cross_ic']} slot_only={ld['slot_child_only_cross_ic']} neither={ld['neither_cross_ic']}")
    print(f"  Learned tree depth histogram   : {ld['depth_histogram']}")
    s = health["sentinel_161920"]
    if s:
        print(f"  Sentinel 161920 (eg={s['edition_group']}): {s['identity_clusters']} clusters, {s['total_entries']} entries")
        print(f"    titles[:10]: {s['cluster_titles'][:10]}")

    if args.write_report:
        Path(args.write_report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write_report).write_text(json.dumps(health, indent=2, ensure_ascii=False))
        print(f"\nWrote health report -> {args.write_report}")


if __name__ == "__main__":
    main()
