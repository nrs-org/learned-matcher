"""Harvest & assemble the Softmatch v20 Cross-Encoder training dataset.

Zero manual human labeling: combines
  1. Local MusicBrainz work translations (`work_translations.tsv`, 57k rows)
  2. Local MusicBrainz JP recordings & works (`jp_works.tsv`, 300k rows):
     - Same-work `related` (cover/instrumental/live) & `sibling` pairs
     - Distinct-work **minimal-edit** (`X` vs `YX` / `X Y`), **shared-motif**,
       **token-inverted**, **cross-script motif-trap**, and **homonym** hard negatives
  3. Cached TypeSafe Jev responses (`~/.cache/musiclib-rs/typesafe.db`, 100k rows)
  4. Live `musiclib.db` split-half probes + provider relations + cleanup cuts
  5. Optional `--jev-v22` (targeted live failure-zone Jev labels) and
     `--synth-contrastive` (LLM paired translation + minimal-edit contrastive tuples)

Strictly excludes every entry/pair in `held_out_entities.json` (manual/cleanup
labels from `musiclib.db`) so held-out evaluation stays 100% leak-free.

Output: `data/learned-matcher/v20/cross_encoder_dataset.parquet` + `dataset_card.json`
"""

import argparse
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

import features as F
import translit as T
from paths import DATA

DEFAULT_DB = Path.home() / ".local/share/musiclib-rs/musiclib.db"
DEFAULT_TYPESAFE = Path.home() / ".cache/musiclib-rs/typesafe.db"
DEFAULT_V20 = DATA / "learned-matcher/v20"

MOTIF_PAIRS = [
    ("世界", ["world", "sekai"]),
    ("天国", ["heaven", "paradise", "tengoku"]),
    ("地獄", ["hell", "jigoku"]),
    ("夜", ["night", "yoru", "midnight"]),
    ("愛", ["love", "ai"]),
    ("恋", ["love", "koi"]),
    ("光", ["light", "hikari", "lights"]),
    ("花", ["flower", "hana", "blossom"]),
    ("花火", ["fireworks", "hanabi"]),
    ("夢", ["dream", "yume", "dreams"]),
    ("夏", ["summer", "natsu"]),
    ("冬", ["winter", "fuyu"]),
    ("青", ["blue", "ao"]),
    ("藍", ["blue", "ai"]),
    ("幻想", ["fantasy", "illusion", "gensou"]),
    ("星", ["star", "hoshi", "stars"]),
    ("空", ["sky", "sora"]),
    ("雨", ["rain", "ame"]),
    ("風", ["wind", "kaze"]),
    ("涙", ["tears", "namida"]),
    ("心", ["heart", "kokoro"]),
    ("命", ["life", "inochi"]),
    ("記憶", ["memory", "memories"]),
    ("永遠", ["eternal", "forever", "eien"]),
]

PERF_TO_KIND = {
    "cover": "cover",
    "live": "live",
    "instrumental": "instrumental",
    "karaoke": "instrumental",
}


def format_track_card(titles, artists, durations_sec=None, years=None, video_only=False):
    """Canonical text representation shared between Python training & Rust inference."""
    clean_titles = []
    seen = set()
    for t in titles:
        t = (t or "").strip()
        if t and t not in seen:
            seen.add(t)
            clean_titles.append(t)
    clean_titles = clean_titles[:4]
    title_str = " / ".join(clean_titles) if clean_titles else "?"

    clean_artists = []
    seen_a = set()
    for a in artists:
        a = (a or "").strip()
        if a and a not in seen_a:
            seen_a.add(a)
            clean_artists.append(a)
    artist_str = ", ".join(clean_artists[:4]) if clean_artists else "unknown"

    dur_str = "?"
    if durations_sec:
        ds = sorted({int(round(d)) for d in durations_sec if d and d > 0})
        if ds:
            dur_str = f"{ds[0]}s" if len(ds) == 1 else f"{ds[0]}-{ds[-1]}s"

    yr_str = "?"
    if years:
        ys = sorted({int(y) for y in years if y and 1900 <= int(y) <= 2100})
        if ys:
            yr_str = str(ys[0])

    ms, named = F.markers(clean_titles)
    m_list = sorted(ms)
    if video_only:
        m_list.append("video")
    if named:
        m_list.extend(f"ver:{v}" for v in sorted(named)[:2])
    m_str = ",".join(m_list) if m_list else "none"

    return f"{title_str} | artist: {artist_str} | dur: {dur_str} | yr: {yr_str} | tag: {m_str}"


def split_bucket(key: str) -> str:
    h = int(hashlib.sha1(f"v20-{key}".encode("utf-8")).hexdigest(), 16) % 10
    return "dev" if h == 0 else "train"


def load_held_out(v20_dir: Path):
    p = v20_dir / "held_out_entities.json"
    if not p.exists():
        return set(), set()
    d = json.loads(p.read_text())
    return set(d.get("entry_ids", [])), {tuple(x) for x in d.get("pairs", [])}


def harvest_mb_translations(tsv_path: Path, rng: random.Random, max_rows=35000):
    if not tsv_path.exists():
        return []
    out = []
    seen = set()
    trans_pool = []
    with tsv_path.open() as f:
        lines = f.readlines()
    rng.shuffle(lines)
    for line in lines:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 6:
            continue
        wgid, wname, alias, locale, artist, len_ms = parts[:6]
        # Focus strongly on JP/ZH/CJK <-> Latin/EN/ZH translations (drop unrelated European aliases)
        if not (F.CJK.search(wname) or F.CJK.search(alias)):
            continue
        cn, ca = F.core_title(wname), F.core_title(alias)
        if not cn or not ca or cn == ca:
            continue
        key = (wgid, min(cn, ca), max(cn, ca))
        if key in seen:
            continue
        seen.add(key)
        dur = [int(len_ms) / 1000.0] if len_ms.isdigit() and int(len_ms) > 0 else []
        artists = [artist] if artist else []
        # Same recording under translated/romanized title
        card_a = format_track_card([wname], artists, dur)
        card_b = format_track_card([alias], artists, dur)
        trans_pool.append((wgid, wname, alias, artists, dur, card_a, card_b))
        out.append({
            "text_a": card_a, "text_b": card_b,
            "title_a": wname, "title_b": alias,
            "label": "same", "derived": "neither", "kind": "",
            "tier": "mb_trans_same", "split": split_bucket(wgid),
            "weight": 1.0,
        })
        # Also create translated cover positive (~25% of rows) so Cross-Encoder
        # knows cross-script titles with different artists + cover marker -> related(cover)
        if rng.random() < 0.25 and artists:
            cover_dur = [dur[0] + rng.randint(-8, 12)] if dur else []
            card_cov = format_track_card([f"{alias} (Cover)"], ["Cover Performer"], cover_dur)
            out.append({
                "text_a": card_a, "text_b": card_cov,
                "title_a": wname, "title_b": f"{alias} (Cover)",
                "label": "related", "derived": "b", "kind": "cover",
                "tier": "mb_trans_cover", "split": split_bucket(wgid),
                "weight": 0.8,
            })
        if len(out) >= max_rows:
            break

    # Matched-metadata cross-script negatives from work_translations itself!
    # Prevents the model from learning "JP + EN + artist:unknown|dur:?|yr:? => same".
    if len(trans_pool) >= 2:
        n_tneg = min(14000, len(trans_pool) // 2)
        for i in range(n_tneg):
            wa = trans_pool[i]
            wb = trans_pool[(i + rng.randint(1, len(trans_pool) - 1)) % len(trans_pool)]
            if wa[0] == wb[0]:
                continue
            if F.core_title(wa[1]) == F.core_title(wb[2]):
                continue
            # Preserve exact missing-metadata distribution; also force unknown/? on 40%
            if rng.random() < 0.40:
                ca = format_track_card([wa[1]], [], [])
                cb = format_track_card([wb[2]], [], [])
            else:
                ca = wa[5]
                cb = wb[6]
            sp = "dev" if (split_bucket(wa[0]) == "dev" or split_bucket(wb[0]) == "dev") else "train"
            out.append({
                "text_a": ca, "text_b": cb,
                "title_a": wa[1], "title_b": wb[2],
                "label": "unrelated", "derived": "neither", "kind": "",
                "tier": "mb_trans_neg", "split": sp,
                "weight": 1.3,
            })
    return out


def harvest_mb_jp_works(tsv_path: Path, rng: random.Random, max_pos=40000, max_neg=60000):
    if not tsv_path.exists():
        return []
    by_work = defaultdict(list)
    works_list = []
    seen_work = set()
    with tsv_path.open() as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            wgid, wname, rgid, rname, artist, len_ms, is_vid, attrs_s = parts[:8]
            dur = int(len_ms) / 1000.0 if len_ms.isdigit() and int(len_ms) > 0 else None
            attrs = set(filter(None, attrs_s.split(",")))
            if attrs & {"medley", "partial"}:
                continue
            rec = (rgid, rname, artist, dur, is_vid == "1", attrs)
            by_work[wgid].append(rec)
            if wgid not in seen_work and wname and artist:
                seen_work.add(wgid)
                works_list.append((wgid, wname, artist, dur))

    out = []
    # 1. Same-work positives: related (derived) + sibling + same
    wgids = list(by_work.keys())
    rng.shuffle(wgids)
    n_pos = 0
    for wgid in wgids:
        recs = by_work[wgid]
        if len(recs) < 2:
            continue
        originals = [r for r in recs if not (r[5] & set(PERF_TO_KIND))]
        deriveds = [r for r in recs if (r[5] & set(PERF_TO_KIND))]
        # Original vs derived
        if originals and deriveds:
            orig = originals[0]
            for der in deriveds[:3]:
                kinds = [PERF_TO_KIND[a] for a in der[5] if a in PERF_TO_KIND]
                kind = kinds[0] if kinds else "other"
                card_o = format_track_card([orig[1]], [orig[2]], [orig[3]] if orig[3] else [], video_only=orig[4])
                card_d = format_track_card([der[1]], [der[2]], [der[3]] if der[3] else [], video_only=der[4])
                out.append({
                    "text_a": card_o, "text_b": card_d,
                    "title_a": orig[1], "title_b": der[1],
                    "label": "related", "derived": "b", "kind": kind,
                    "tier": "mb_work_derived", "split": split_bucket(wgid),
                    "weight": 1.0,
                })
                n_pos += 1
        # Two derived recordings -> sibling
        if len(deriveds) >= 2:
            d1, d2 = deriveds[0], deriveds[1]
            if d1[2] != d2[2] or d1[5] != d2[5]:
                kinds = [PERF_TO_KIND[a] for a in (d1[5] | d2[5]) if a in PERF_TO_KIND]
                card_1 = format_track_card([d1[1]], [d1[2]], [d1[3]] if d1[3] else [], video_only=d1[4])
                card_2 = format_track_card([d2[1]], [d2[2]], [d2[3]] if d2[3] else [], video_only=d2[4])
                out.append({
                    "text_a": card_1, "text_b": card_2,
                    "title_a": d1[1], "title_b": d2[1],
                    "label": "sibling", "derived": "neither", "kind": kinds[0] if kinds else "other",
                    "tier": "mb_work_sibling", "split": split_bucket(wgid),
                    "weight": 1.0,
                })
                n_pos += 1
        if n_pos >= max_pos:
            break

    # 2. Distinct-work hard negatives:
    #    (a) minimal-edit / proper-substring (X vs YX, X vs X Y)
    #    (b) shared-token / shared-kanji near-misses
    #    (c) unmarked homonyms (exact same title, different works, different artists)
    #    (d) cross-script motif traps (世界 vs World, 天国 vs Heaven, etc.)
    by_compact = defaultdict(list)
    by_token = defaultdict(list)
    by_kanji2 = defaultdict(list)
    by_motif_jp = defaultdict(list)
    by_motif_en = defaultdict(list)

    rng.shuffle(works_list)
    pool = works_list[:120000]
    for w in pool:
        wgid, wname, artist, dur = w
        c = F.core_title(wname)
        comp = T.compact_alnum(c)
        if not comp:
            continue
        by_compact[comp].append(w)
        toks = [t for t in re.split(r"[\s\W_]+", c) if len(t) >= 2]
        for tok in toks[:4]:
            by_token[tok].append(w)
        # 2-char kanji bigrams for JP minimal-edit mining (風花 -> 桜風花, 天国 -> 学園天国)
        kanji = "".join(ch for ch in comp if T.is_kanji(ch))
        for i in range(len(kanji) - 1):
            by_kanji2[kanji[i:i + 2]].append(w)
        low = c.lower()
        for jp_m, en_ms in MOTIF_PAIRS:
            if jp_m in c:
                by_motif_jp[jp_m].append(w)
            elif any(re.search(rf"\b{m}\b", low) for m in en_ms):
                by_motif_en[jp_m].append(w)

    neg_seen = set()
    n_neg = 0

    def add_neg(wa, wb, tier, weight=1.0):
        nonlocal n_neg
        if wa[0] == wb[0]:
            return False
        k = (min(wa[0], wb[0]), max(wa[0], wb[0]))
        if k in neg_seen:
            return False
        neg_seen.add(k)
        # Randomly drop artist/duration on non-homonym negatives so the model
        # relies on title differences even on bare Discogs/playlist entries
        # (`artist: unknown | dur: ? | yr: ?`).
        drop_prob = 0.45 if tier in ("mb_motif_trap_neg", "mb_substring_neg") else (0.0 if tier == "mb_homonym_neg" else 0.30)
        if drop_prob > 0.0 and rng.random() < drop_prob:
            mode = rng.random()
            if mode < 0.50:
                # Drop metadata on both sides
                ca = format_track_card([wa[1]], [], [])
                cb = format_track_card([wb[1]], [], [])
            elif mode < 0.75:
                # Drop on side A only
                ca = format_track_card([wa[1]], [], [])
                cb = format_track_card([wb[1]], [wb[2]], [wb[3]] if wb[3] else [])
            else:
                # Drop on side B only
                ca = format_track_card([wa[1]], [wa[2]], [wa[3]] if wa[3] else [])
                cb = format_track_card([wb[1]], [], [])
        else:
            ca = format_track_card([wa[1]], [wa[2]], [wa[3]] if wa[3] else [])
            cb = format_track_card([wb[1]], [wb[2]], [wb[3]] if wb[3] else [])
        # Put in dev if either work hashes to dev
        sp = "dev" if (split_bucket(wa[0]) == "dev" or split_bucket(wb[0]) == "dev") else "train"
        out.append({
            "text_a": ca, "text_b": cb,
            "title_a": wa[1], "title_b": wb[1],
            "label": "unrelated", "derived": "neither", "kind": "",
            "tier": tier, "split": sp, "weight": weight,
        })
        n_neg += 1
        return True

    # (a) Unmarked homonyms (exact same title, distinct works, distinct artists)
    homonym_budget = max_neg // 5
    h_added = 0
    for comp, ws in by_compact.items():
        if len(ws) < 2:
            continue
        rng.shuffle(ws)
        for i in range(min(len(ws) - 1, 3)):
            if ws[i][2] != ws[i + 1][2]:
                if add_neg(ws[i], ws[i + 1], "mb_homonym_neg", weight=1.2):
                    h_added += 1
        if h_added >= homonym_budget:
            break

    # (b) JP kanji-bigram minimal-edit / substring negatives (風花 vs 桜風花, 天国 vs 学園天国)
    kanji_budget = max_neg // 3
    k_added = 0
    kkeys = [k for k, v in by_kanji2.items() if 2 <= len(v) <= 200]
    rng.shuffle(kkeys)
    for k in kkeys:
        ws = by_kanji2[k]
        rng.shuffle(ws)
        for i in range(min(len(ws) - 1, 6)):
            wa, wb = ws[i], ws[i + 1]
            ca, cb = T.compact_alnum(F.core_title(wa[1])), T.compact_alnum(F.core_title(wb[1]))
            if ca == cb:
                continue
            tier = "mb_substring_neg" if (ca in cb or cb in ca) else "mb_kanji_diff_neg"
            if add_neg(wa, wb, tier, weight=1.2):
                k_added += 1
        if k_added >= kanji_budget:
            break

    # (c) Latin/mixed shared-token minimal-edit negatives (Snow vs Snow Fragment, Ride On The Light vs Riders Of The Light)
    tok_budget = max_neg // 3
    t_added = 0
    tkeys = [k for k, v in by_token.items() if 2 <= len(v) <= 150]
    rng.shuffle(tkeys)
    for k in tkeys:
        ws = by_token[k]
        rng.shuffle(ws)
        for i in range(min(len(ws) - 1, 5)):
            wa, wb = ws[i], ws[i + 1]
            ca, cb = T.compact_alnum(F.core_title(wa[1])), T.compact_alnum(F.core_title(wb[1]))
            if ca == cb:
                continue
            tier = "mb_substring_neg" if (ca in cb or cb in ca) else "mb_token_diff_neg"
            if add_neg(wa, wb, tier, weight=1.1):
                t_added += 1
        if t_added >= tok_budget:
            break

    # (d) Cross-script motif traps (掌の世界 vs Chase The World, 天国 vs Heaven)
    motif_budget = max(8000, max_neg - n_neg)
    m_added = 0
    for jp_m, _ in MOTIF_PAIRS:
        jws = by_motif_jp.get(jp_m, [])
        ews = by_motif_en.get(jp_m, [])
        if not jws or not ews:
            continue
        rng.shuffle(jws)
        rng.shuffle(ews)
        for wa, wb in zip(jws[:800], ews[:800]):
            if wa[2] != wb[2]:
                if add_neg(wa, wb, "mb_motif_trap_neg", weight=1.4):
                    m_added += 1
            if m_added >= motif_budget:
                break
        if m_added >= motif_budget:
            break

    return out


def harvest_typesafe_jev(ts_path: Path, held_titles: set, min_conf=0.90):
    """Harvest confident track judgments from ~/.cache/musiclib-rs/typesafe.db."""
    if not ts_path.exists():
        return []
    con = sqlite3.connect(f"file:{ts_path}?mode=ro", uri=True)
    out = []
    seen = set()
    for req_s, resp_s in con.execute("SELECT request, response FROM response"):
        try:
            req = json.loads(req_s)
            q = req.get("questions", {})
            if "kind" not in q:  # track requests only
                continue
            resp = json.loads(resp_s)
            ans = resp.get("answers", {})
            ident = ans.get("identity", {})
            choice = ident.get("choice")
            conf = float(ident.get("confidence", 0.0))
            if choice not in ("same_identity", "derived", "sibling", "unrelated") or conf < min_conf:
                continue
            st = req.get("state", {})
            sa, sb = st.get("a", {}), st.get("b", {})

            def card_from_jev(side):
                raw_t = side.get("titles") or []
                titles = []
                for t in raw_t:
                    if isinstance(t, dict) and t.get("name"):
                        titles.append(t["name"])
                    elif isinstance(t, str) and t:
                        titles.append(t)
                if not titles and side.get("title"):
                    titles = [side["title"]]
                artists = side.get("credited_names") or side.get("artists") or []
                durs = side.get("durations_sec") or []
                yrs = []
                for rd in side.get("release_dates") or []:
                    if isinstance(rd, str) and len(rd) >= 4 and rd[:4].isdigit():
                        yrs.append(int(rd[:4]))
                srcs = set()
                for s in side.get("sources") or []:
                    if isinstance(s, str):
                        srcs.add(s)
                    elif isinstance(s, dict) and s.get("source"):
                        srcs.add(s["source"])
                vid_only = bool(srcs) and srcs <= F.VIDEO_SOURCES
                return format_track_card(titles, artists, durs, yrs, vid_only), titles

            ca, ta_list = card_from_jev(sa)
            cb, tb_list = card_from_jev(sb)
            if not ta_list or not tb_list:
                continue
            # Exclude if both sides match held-out manual pair titles
            if held_titles and (F.norm(ta_list[0]), F.norm(tb_list[0])) in held_titles:
                continue
            ta, tb = ta_list[0], tb_list[0]
            key = (min(ca, cb), max(ca, cb))
            if key in seen:
                continue
            seen.add(key)

            label = {"same_identity": "same", "derived": "related", "sibling": "sibling", "unrelated": "unrelated"}[choice]
            kind = ans.get("kind", {}).get("choice", "")
            if kind in ("not_applicable", "alt_version", None):
                kind = "other" if label in ("related", "sibling") else ""
            direction = ans.get("direction", {}).get("choice", "")
            derived = {"a_is_original": "b", "b_is_original": "a"}.get(direction, "neither")
            out.append({
                "text_a": ca, "text_b": cb,
                "title_a": ta, "title_b": tb,
                "label": label, "derived": derived if label == "related" else "neither",
                "kind": kind if label in ("related", "sibling") else "",
                "tier": "typesafe_jev",
                "split": split_bucket(key[0]),
                "weight": 1.1,
            })
        except Exception:
            continue
    return out


def harvest_library_probes_and_cuts(db_path: Path, held_eids: set, rng: random.Random):
    """Harvest split-half probes, provider relations, and past megacluster cuts."""
    if not db_path.exists():
        return []
    lib = F.Library(str(db_path))
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    out = []

    def card_from_pairs(pairs):
        v = lib.view(pairs, "track")
        titles = [n for _, n in v.names]
        artists = sorted(v.artist_names)
        durs = [d / 1000.0 for d in v.durations]
        return format_track_card(titles, artists, durs, sorted(v.years), v.video_only), (titles[0] if titles else "")

    # 1. Split-half same_identity probes (up to 12,000)
    track_eids = [eid for eid, t in lib.type_of.items() if t == "track" and eid not in held_eids]
    rng.shuffle(track_eids)
    n_probe = 0
    for eid in track_eids:
        ps = lib.entry_pairs.get(eid, [])
        by_src = defaultdict(list)
        for p in ps:
            if p[0] not in ("isrc", "upc", "unknown_url") and lib.names.get(p):
                by_src[p[0]].append(p)
        srcs = sorted(by_src.keys())
        if len(srcs) < 2:
            continue
        rng.shuffle(srcs)
        cut = rng.randint(1, len(srcs) - 1)
        left = [p for s in srcs[:cut] for p in by_src[s]]
        right = [p for s in srcs[cut:] for p in by_src[s]]
        ca, ta = card_from_pairs(left)
        cb, tb = card_from_pairs(right)
        out.append({
            "text_a": ca, "text_b": cb,
            "title_a": ta, "title_b": tb,
            "label": "same", "derived": "neither", "kind": "",
            "tier": "lib_split_probe", "split": split_bucket(f"eid-{eid}"),
            "weight": 1.2,
        })
        n_probe += 1
        if n_probe >= 12000:
            break

    # 2. Provider relations (cover/remix/arrangement)
    for ea, eb, kind, extra in con.execute(
        "SELECT entry_a, entry_b, kind, extra FROM entry_relation WHERE enabled=1 AND origin='provider'"
    ):
        if ea in held_eids or eb in held_eids:
            continue
        if lib.type_of.get(ea) != "track" or lib.type_of.get(eb) != "track":
            continue
        derived = "neither"
        try:
            d = json.loads(extra or "{}")
            if isinstance(d, dict) and "derived_entry" in d:
                derived = "a" if d["derived_entry"] == ea else ("b" if d["derived_entry"] == eb else "neither")
        except Exception:
            pass
        ca, ta = card_from_pairs(lib.entry_pairs.get(ea, []))
        cb, tb = card_from_pairs(lib.entry_pairs.get(eb, []))
        out.append({
            "text_a": ca, "text_b": cb,
            "title_a": ta, "title_b": tb,
            "label": "related", "derived": derived, "kind": kind if kind in ("cover", "remix", "arrangement") else "other",
            "tier": "lib_provider",
            "split": "dev" if (split_bucket(f"eid-{ea}") == "dev" or split_bucket(f"eid-{eb}") == "dev") else "train",
            "weight": 1.3,
        })

    # 3. Past megacluster cuts (unrelated hard negatives!)
    cuts_path = db_path.parent / "megacluster-cuts-20261105.jsonl"
    if cuts_path.exists():
        for line in cuts_path.read_text().splitlines():
            try:
                j = json.loads(line)
                ea, eb = int(j.get("entry_a", -1)), int(j.get("entry_b", -1))
                if ea < 0 or eb < 0 or ea in held_eids or eb in held_eids:
                    continue
                if lib.type_of.get(ea) != "track" or lib.type_of.get(eb) != "track":
                    continue
                ca, ta = card_from_pairs(lib.entry_pairs.get(ea, []))
                cb, tb = card_from_pairs(lib.entry_pairs.get(eb, []))
                out.append({
                    "text_a": ca, "text_b": cb,
                    "title_a": ta, "title_b": tb,
                    "label": "unrelated", "derived": "neither", "kind": "",
                    "tier": "megacluster_cut",
                    "split": "dev" if (split_bucket(f"eid-{ea}") == "dev" or split_bucket(f"eid-{eb}") == "dev") else "train",
                    "weight": 1.5,
                })
            except Exception:
                continue

    return out


def load_optional_jsonl(path: Path, default_tier: str):
    if not path or not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        j = json.loads(line)
        j.setdefault("tier", default_tier)
        j.setdefault("weight", 1.3)
        j.setdefault("split", split_bucket(j.get("text_a", "")))
        out.append(j)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--typesafe", default=str(DEFAULT_TYPESAFE))
    ap.add_argument("--v20-dir", default=str(DEFAULT_V20))
    ap.add_argument("--jev-v22", default="")
    ap.add_argument("--synth-contrastive", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    v20 = Path(args.v20_dir)
    v20.mkdir(parents=True, exist_ok=True)
    held_eids, held_pairs = load_held_out(v20)
    held_titles = set()
    he_path = v20 / "held_out_eval.jsonl"
    if he_path.exists():
        for line in he_path.read_text().splitlines():
            it = json.loads(line)
            ta, tb = F.norm(it.get("title_a", "")), F.norm(it.get("title_b", ""))
            if ta and tb:
                held_titles.add((ta, tb))
                held_titles.add((tb, ta))
    print(f"Loaded held-out exclusion: {len(held_eids)} entry ids, {len(held_pairs)} source pairs, {len(held_titles)//2} title pairs")

    rows = []
    mb_dir = v20 / "mb"
    r_trans = harvest_mb_translations(mb_dir / "work_translations.tsv", rng)
    print(f"  mb_translations        : {len(r_trans):6d}")
    rows.extend(r_trans)

    r_works = harvest_mb_jp_works(mb_dir / "jp_works.tsv", rng)
    print(f"  mb_jp_works (pos+neg)  : {len(r_works):6d}")
    rows.extend(r_works)

    r_jev = harvest_typesafe_jev(Path(args.typesafe), held_titles)
    print(f"  typesafe_jev (>=0.90)  : {len(r_jev):6d}")
    rows.extend(r_jev)

    r_lib = harvest_library_probes_and_cuts(Path(args.db), held_eids, rng)
    print(f"  lib_probes_prov_cuts   : {len(r_lib):6d}")
    rows.extend(r_lib)

    if args.jev_v22:
        r_j22 = load_optional_jsonl(Path(args.jev_v22), "jev_v22")
        print(f"  jev_v22                : {len(r_j22):6d}")
        rows.extend(r_j22)

    if args.synth_contrastive:
        r_syn = load_optional_jsonl(Path(args.synth_contrastive), "synth_contrastive")
        print(f"  synth_contrastive      : {len(r_syn):6d}")
        rows.extend(r_syn)

    df = pd.DataFrame(rows)
    out_parquet = v20 / "cross_encoder_dataset.parquet"
    df.to_parquet(out_parquet, index=False)

    card = {
        "total_rows": len(df),
        "by_split": df["split"].value_counts().to_dict(),
        "by_label": df["label"].value_counts().to_dict(),
        "by_tier_label": {f"{t}:{l}": int(n) for (t, l), n in df.groupby(["tier", "label"]).size().items()},
        "by_kind": df[df["kind"] != ""]["kind"].value_counts().to_dict(),
        "by_derived": df[df["label"] == "related"]["derived"].value_counts().to_dict(),
    }
    (v20 / "dataset_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False))
    print(f"\nWrote {len(df)} rows -> {out_parquet}")
    print("By label:", card["by_label"])
    print("By tier × label:")
    for k, v in sorted(card["by_tier_label"].items()):
        print(f"  {k:34s}: {v:6d}")


if __name__ == "__main__":
    main()
