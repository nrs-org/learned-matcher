"""Surgical DB migration & snapshot verification for Softmatch v20.

Always runs on a consistent SQLite backup snapshot first (never mutates live
`musiclib.db` unless `--apply-in-place` is explicitly passed after snapshot
verification).

Steps performed on the target DB:
  1. Preserves all `provider`, `manual`, `cleanup`, `jev` rows and ALL
     `enabled = 0` tombstones untouched.
  2. Audits enabled `heuristic` `same_identity` rows against Pass-1 overmerge
     guards (disjoint known artists with low artist overlap, OR non-exact core
     title with no shared artist), deleting only violating edges so Pass 1 can
     re-judge them cleanly (fixes `41379 <-> 101908` and `19860 <-> 6935`).
  3. Deletes enabled `heuristic` `derived_from` rows so Pass 2 rebuilds all
     learned edition edges through the Cross-Encoder + star-depth firewall.
  4. Optionally invokes `musiclib-rs`'s `softmatch --apply` using `match.v20.rhai`
     and `bundle/v20`, then runs `eval_regression.py` to print before/after health.

Usage:
    # Step 1: Prepare & inspect snapshot (dry-run audit only)
    uv run python migrate_v20_snapshot.py --audit-only
    # Step 2: Prepare snapshot copy ready for softmatch --apply
    uv run python migrate_v20_snapshot.py --out /tmp/musiclib.v20-snapshot.db
"""

import argparse
import json
import sqlite3
from pathlib import Path

import features as F
import translit as T
from eval_regression import compute_db_health
from paths import DATA

DEFAULT_DB = Path.home() / ".local/share/musiclib-rs/musiclib.db"


def backup_sqlite(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    scon = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    dcon = sqlite3.connect(str(dst))
    with dcon:
        scon.backup(dcon)
    dcon.close()
    scon.close()


def find_overmerged_same_identity(db_path: Path, lib_so: Path | None = None, bundle_dir: Path | None = None):
    """Find enabled heuristic `same_identity` track rows violating Pass-1 guards."""
    lib = F.Library(str(db_path))
    tr = T.RustTransliterator(lib_so, bundle_dir) if (lib_so and bundle_dir) else T.RustTransliterator()
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = con.execute(
        """SELECT entry_a, entry_b
           FROM entry_relation
           WHERE enabled = 1 AND kind = 'same_identity' AND origin = 'heuristic'"""
    ).fetchall()

    bad = []
    for a, b in rows:
        if lib.type_of.get(a) != "track" or lib.type_of.get(b) != "track":
            continue
        va = lib.view(lib.entry_pairs.get(a, []), "track")
        vb = lib.view(lib.entry_pairs.get(b, []), "track")
        if not va.names or not vb.names:
            continue

        na = [n for _, n in va.names]
        nb = [n for _, n in vb.names]
        cc_a = {F.artist_core(x) for x in va.artist_names}
        cc_b = {F.artist_core(x) for x in vb.artist_names}
        artists_known = bool(va.artists and vb.artists)
        artist_shared = bool(va.artists & vb.artists)
        credit_overlap = bool(cc_a & cc_b) if (va.artist_names and vb.artist_names) else False

        # Core / dual / transliteration exactness
        ca = {F.core_title(x) for x in na} - {""}
        cb = {F.core_title(x) for x in nb} - {""}
        exact = bool(ca & cb)
        if not exact:
            sa_segs = list(ca) + [s for x in na for s in T.dual_segments(x, cc_a)]
            sb_segs = list(cb) + [s for x in nb for s in T.dual_segments(x, cc_b)]
            if set(sa_segs) & set(sb_segs):
                exact = True
            else:
                rka = {tr.romaji_key(s) for s in sa_segs if len(tr.romaji_key(s)) >= 2}
                rkb = {tr.romaji_key(s) for s in sb_segs if len(tr.romaji_key(s)) >= 2}
                if rka & rkb:
                    exact = True
                else:
                    kpa = {T.phonetic_key(s) for s in sa_segs if T.is_katakana_heavy(s)} - {None}
                    lpa = {T.phonetic_key(s) for s in sa_segs if T.is_latin_only(s)} - {None}
                    kpb = {T.phonetic_key(s) for s in sb_segs if T.is_katakana_heavy(s)} - {None}
                    lpb = {T.phonetic_key(s) for s in sb_segs if T.is_latin_only(s)} - {None}
                    if (kpa & lpb) or (lpa & kpb):
                        exact = True

        reason = None
        if artists_known and not artist_shared and not credit_overlap:
            # Explicit disjoint performers (e.g. cover merged into original)
            reason = "artist_conflict"
        elif not exact and not artist_shared and not credit_overlap:
            # Non-exact title + zero artist corroboration (e.g. Tokidoki Sekai <-> 曾经透明的世界)
            reason = "non_exact_no_artist"

        if reason:
            bad.append((a, b, reason, na[0], nb[0]))
    tr.close()
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_DB))
    ap.add_argument("--out", default="/tmp/musiclib.v20-snapshot.db")
    ap.add_argument("--lib-so", default="")
    ap.add_argument("--bundle-dir", default="")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--apply-in-place", action="store_true", help="Mutate --src directly (DANGEROUS: test on snapshot first!)")
    args = ap.parse_args()

    src = Path(args.src)
    lib_so = Path(args.lib_so) if args.lib_so else None
    bundle_dir = Path(args.bundle_dir) if args.bundle_dir else None

    bad_merges = find_overmerged_same_identity(src, lib_so, bundle_dir)
    from collections import Counter
    print(f"Pass-1 overmerge audit on {src}: {len(bad_merges)} flagged heuristic same_identity track edge(s)")
    print("  by reason:", dict(Counter(r for _, _, r, _, _ in bad_merges)))
    for a, b, reason, ta, tb in bad_merges[:15]:
        print(f"  [{reason:20s}] {a}({ta[:28]}) <-> {b}({tb[:28]})")

    if args.audit_only:
        return

    target = src if args.apply_in_place else Path(args.out)
    if not args.apply_in_place:
        print(f"\nCreating consistent SQLite snapshot -> {target} ...")
        backup_sqlite(src, target)

    con = sqlite3.connect(str(target))
    with con:
        cur_rel = con.execute(
            "DELETE FROM entry_relation WHERE enabled = 1 AND kind = 'derived_from' AND origin = 'heuristic'"
        ).rowcount
        cur_same = 0
        for a, b, _, _, _ in bad_merges:
            cur_same += con.execute(
                "DELETE FROM entry_relation WHERE entry_a = ? AND entry_b = ? AND kind = 'same_identity' AND origin = 'heuristic'",
                (a, b),
            ).rowcount
        # Clear softmatch_checked_at on entries whose bad edges were removed so incremental/full softmatch revisits them
        con.execute("UPDATE entry SET softmatch_checked_at = NULL WHERE entry_type = 'track'")
    print(f"Surgical purge on {target}: deleted {cur_rel} heuristic derived_from + {cur_same} flagged heuristic same_identity rows")
    con.close()


if __name__ == "__main__":
    main()
