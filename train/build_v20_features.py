"""Augment `train_features.parquet` with the 13 v20 deterministic translit &
alarming-diff features (using `libinference.so`'s Vibrato IPADIC) and write
`train_features_v20.parquet` without overwriting the v19 baseline parquet.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import features as F
import translit as T
from paths import DATA

OUT = DATA / "learned-matcher"


def side_translit_cache(v: F.View, tr: T.RustTransliterator):
    na = [n for _, n in v.names]
    cc = {F.artist_core(x) for x in v.artist_names}
    cores = {F.core_title(x) for x in na} - {""}
    all_s, dual_only = list(cores), set()
    for raw in na:
        for seg in T.dual_segments(raw, cc):
            if seg not in cores:
                dual_only.add(seg)
            if seg not in all_s:
                all_s.append(seg)
    rks, kata_pks, lat_pks, comps, toks, kanjis = set(), set(), set(), [], [], []
    for seg in all_s:
        rk = tr.romaji_key(seg)
        if len(rk) >= 2:
            rks.add(rk)
        pk = T.phonetic_key(seg)
        if pk:
            if T.is_katakana_heavy(seg):
                kata_pks.add(pk)
            elif T.is_latin_only(seg):
                lat_pks.add(pk)
        comps.append(T.compact_alnum(seg))
        toks.append(tr.content_tokens(seg, cc))
        kanjis.append(T.kanji_set(seg))
    cjk = sum(bool(F.CJK.search(x)) for x in na) / max(len(na), 1)
    return cores, dual_only, rks, kata_pks, lat_pks, comps, toks, kanjis, cjk, cc, v.artists, v.artist_names


def compute_13(sa, sb, artist_enc):
    ca_, da_only, rka, kpa, lpa, cmp_a, tok_a, knj_a, cjk_a, cc_a, art_a, an_a = sa
    cb_, db_only, rkb, kpb, lpb, cmp_b, tok_b, knj_b, cjk_b, cc_b, art_b, an_b = sb
    core_exact = bool(ca_ & cb_)
    dual_segment_exact = (not core_exact) and (
        any(s in cb_ or s in db_only for s in da_only) or any(s in ca_ for s in db_only)
    )
    translit_exact = bool(rka & rkb)
    katakana_phonetic_exact = bool((kpa & lpb) or (lpa & kpb))
    exact_core_any = core_exact or dual_segment_exact or translit_exact or katakana_phonetic_exact
    same_script = (cjk_a >= 0.5) == (cjk_b >= 0.5)
    title_regime = 0.0 if exact_core_any else (1.0 if same_script else 2.0)

    best_ratio = float("inf")
    best_dist = best_ut_max = best_ut_sum = best_uk_max = np.nan
    any_sub = any_inv = False
    for ia, comp_a in enumerate(cmp_a):
        if not comp_a:
            continue
        for ib, comp_b in enumerate(cmp_b):
            if not comp_b:
                continue
            if comp_a != comp_b and ((len(comp_a) >= 2 and comp_a in comp_b) or (len(comp_b) >= 2 and comp_b in comp_a)):
                any_sub = True
            if T.is_token_order_inverted(tok_a[ia], tok_b[ib]):
                any_inv = True
            d = T.levenshtein(comp_a, comp_b)
            ratio = d / max(len(comp_a), len(comp_b), 1)
            if ratio < best_ratio:
                best_ratio = ratio
                best_dist = float(d)
                sta, stb = set(tok_a[ia]), set(tok_b[ib])
                ua, ub = len(sta - stb), len(stb - sta)
                best_ut_max = float(max(ua, ub))
                best_ut_sum = float(ua + ub)
                uka, ukb = len(knj_a[ia] - knj_b[ib]), len(knj_b[ib] - knj_a[ia])
                best_uk_max = float(max(uka, ukb))
    if not np.isfinite(best_ratio):
        best_ratio = np.nan

    credit_overlap = bool(cc_a & cc_b) if (an_a and an_b) else False
    artist_conflict = (
        bool(art_a) and bool(art_b)
        and not (art_a & art_b)
        and not credit_overlap
        and (np.isnan(artist_enc) or artist_enc < 0.75)
    )
    return (
        float(translit_exact), float(katakana_phonetic_exact), float(dual_segment_exact),
        float(exact_core_any), title_regime, best_ut_max, best_ut_sum, best_uk_max,
        float(any_sub), float(any_inv), best_dist, best_ratio, float(artist_conflict),
    )


def main():
    t0 = time.time()
    lib_so = Path("/home/ayaneso/dev/nrs-org/learned-matcher/target/release/libinference.so")
    # Ensure bundle/v19 sees ipadic/system.dic.zst via a temporary symlink if needed
    bundle_dir = OUT / "bundle/v19"
    ip_src = OUT / "ipadic/system.dic.zst"
    ip_link = OUT / "bundle/ipadic"
    if ip_src.exists() and not ip_link.exists():
        ip_link.symlink_to(OUT / "ipadic")
    tr = T.RustTransliterator(lib_so, bundle_dir)
    print(f"RustTransliterator loaded (IPADIC={tr._h is not None}) {time.time() - t0:.1f}s")

    df = pd.read_parquet(OUT / "train_features.parquet")
    examples = [json.loads(l) for l in (OUT / "examples.jsonl").read_text().splitlines()]
    assert len(df) == len(examples), f"length mismatch: {len(df)} vs {len(examples)}"

    lib = F.Library(str(DATA / "eval/live-2026-10-03.db"))
    side_cache = {}

    def get_side(pairs, typ):
        key = (typ, tuple(map(tuple, pairs)))
        if key not in side_cache:
            side_cache[key] = side_translit_cache(lib.view(pairs, typ), tr)
        return side_cache[key]

    a_encs = df["artist_enc_max"].to_numpy()
    cols = [
        "translit_exact", "katakana_phonetic_exact", "dual_segment_exact",
        "exact_core_any", "title_regime", "unmatched_tok_max", "unmatched_tok_sum",
        "unmatched_kanji_max", "is_strict_substring", "token_order_inverted",
        "core_edit_dist", "core_edit_ratio", "artist_conflict",
    ]
    mat = np.empty((len(examples), len(cols)), dtype=np.float64)
    for i, e in enumerate(examples):
        sa = get_side(e["left"], e["type"])
        sb = get_side(e["right"], e["type"])
        mat[i] = compute_13(sa, sb, float(a_encs[i]))
    for j, c in enumerate(cols):
        df[c] = mat[:, j]

    out = OUT / "v20/train_features_v20.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    tr.close()
    print(f"Wrote {out} {df.shape} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
