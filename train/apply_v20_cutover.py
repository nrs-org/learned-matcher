"""Atomic live cutover helper: applies verified v20 `heuristic` entry_relation
state from `musiclib.v20-snapshot.db` onto live `musiclib.db` after a full
`VACUUM INTO` backup on the external SSD.

Strictly preserves:
  - 100% of live entries, sources, aliases, play history, playlists
  - 100% of `provider`, `manual`, `cleanup`, `jev` relations
  - 100% of `enabled = 0` tombstones and `different_identity`/`different_song` blocks
"""

import argparse
import sqlite3
from pathlib import Path

DEFAULT_LIVE = Path.home() / ".local/share/musiclib-rs/musiclib.db"
DEFAULT_SNAP = Path("/run/media/ayaneso/0c4b0053-b013-4d85-ab0e-49097c7c9c0e/tempig/musiclib.v20-snapshot.db")
DEFAULT_BACKUP = Path("/run/media/ayaneso/0c4b0053-b013-4d85-ab0e-49097c7c9c0e/tempig/musiclib.db.pre-v20-cutover-20261201")


def counts(con):
    return dict(
        con.execute(
            "SELECT origin || ':' || kind || ':' || enabled, COUNT(*) FROM entry_relation GROUP BY origin, kind, enabled"
        ).fetchall()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default=str(DEFAULT_LIVE))
    ap.add_argument("--snap", default=str(DEFAULT_SNAP))
    ap.add_argument("--backup", default=str(DEFAULT_BACKUP))
    ap.add_argument("--skip-backup", action="store_true")
    args = ap.parse_args()

    live = Path(args.live)
    snap = Path(args.snap)
    backup = Path(args.backup)

    con = sqlite3.connect(str(live), timeout=60.0)
    con.execute("PRAGMA busy_timeout = 60000;")

    before_entries = con.execute("SELECT COUNT(*) FROM entry").fetchone()[0]
    before_non_heur = con.execute("SELECT COUNT(*) FROM entry_relation WHERE origin != 'heuristic' OR enabled = 0").fetchone()[0]
    before_map = counts(con)
    print(f"Live DB before: {before_entries} entries, {before_non_heur} protected non-heuristic/tombstone rows")

    if args.skip_backup and backup.exists():
        print(f"Using existing backup -> {backup} ({backup.stat().st_size / 1e6:.1f} MB)")
    else:
        if backup.exists():
            backup.unlink()
        print(f"Creating VACUUM INTO backup -> {backup} ...")
        con.execute("VACUUM INTO ?", (str(backup),))
        print(f"Backup written ({backup.stat().st_size / 1e6:.1f} MB)")

    scon = sqlite3.connect(f"file:{snap}?mode=ro", uri=True)

    # Build set of live blocked unordered pairs (different_identity / different_song / disabled tombstones)
    blocked = set()
    for a, b in con.execute(
        """SELECT entry_a, entry_b FROM entry_relation
           WHERE (enabled = 1 AND kind IN ('different_identity', 'different_song'))
              OR (enabled = 0 AND kind IN ('same_identity', 'derived_from'))"""
    ):
        blocked.add((min(a, b), max(a, b)))

    # Fetch verified heuristic rows from snapshot
    snap_rows = scon.execute(
        """SELECT entry_a, entry_b, kind, confidence, origin, enabled, extra
           FROM entry_relation
           WHERE origin = 'heuristic' AND enabled = 1 AND kind IN ('same_identity', 'derived_from')"""
    ).fetchall()

    # Fetch new heuristic dedup_feedback rows written during snapshot softmatch
    snap_fb = scon.execute(
        """SELECT entry_a, entry_b, judgment, origin, model_version, probability,
                  candidate_channels, features, evidence, note, supersedes_id, created_at
           FROM dedup_feedback
           WHERE id > 193410 AND origin = 'heuristic'"""
    ).fetchall()
    scon.close()

    filtered = []
    skipped_blocked = 0
    for r in snap_rows:
        a, b = r[0], r[1]
        if (min(a, b), max(a, b)) in blocked:
            skipped_blocked += 1
            continue
        filtered.append(r)

    with con:
        del_n = con.execute(
            "DELETE FROM entry_relation WHERE origin = 'heuristic' AND enabled = 1 AND kind IN ('same_identity', 'derived_from')"
        ).rowcount
        ins_n = 0
        for r in filtered:
            ins_n += con.execute(
                """INSERT OR IGNORE INTO entry_relation
                   (entry_a, entry_b, kind, confidence, origin, enabled, extra)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                r,
            ).rowcount
        fb_n = 0
        for r in snap_fb:
            fb_n += con.execute(
                """INSERT INTO dedup_feedback
                   (entry_a, entry_b, judgment, origin, model_version, probability,
                    candidate_channels, features, evidence, note, supersedes_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                r,
            ).rowcount
        # Trigger MusicDb::new -> rebuild_display_groups() cleanly on server startup
        con.execute("DELETE FROM display_group")
        con.execute("DELETE FROM display_group_dirty")
        con.execute("PRAGMA user_version = 12")

    after_entries = con.execute("SELECT COUNT(*) FROM entry").fetchone()[0]
    after_non_heur = con.execute("SELECT COUNT(*) FROM entry_relation WHERE origin != 'heuristic' OR enabled = 0").fetchone()[0]
    assert after_entries == before_entries, f"Entry count changed: {before_entries} -> {after_entries}"
    assert after_non_heur == before_non_heur, f"Protected row count changed: {before_non_heur} -> {after_non_heur}"

    print(f"Cutover committed: deleted {del_n} old heuristic rows, inserted {ins_n} v20 heuristic rows (skipped {skipped_blocked} live-blocked), +{fb_n} dedup_feedback rows")
    after_map = counts(con)
    for k in sorted(set(before_map) | set(after_map)):
        b, a = before_map.get(k, 0), after_map.get(k, 0)
        if b != a:
            print(f"  {k:34s}: {b:7d} -> {a:7d}")
    con.close()


if __name__ == "__main__":
    main()
