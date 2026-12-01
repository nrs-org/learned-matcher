// Softmatch v20 cascade policy:
//   Stage 1: Deterministic vibrato/IPADIC transliteration + alarming-diff regime
//            + clean v20 GBDT (no raw d0..63/p0..63 embedding coordinates).
//   Stage 2: Multi-head Track Cross-Encoder (HEAD_CROSS = 4) verifies all
//            non-exact / cross-script / artist-conflict track pairs and ALL
//            Pass-2 edition RELATE nominations (symmetric cls_4 + antisymmetric dir_3).
//   Stage 3: Jev (rhai/jev.rhai) verifies only the narrow DEFER band.
//
// Bundle: `MUSICLIB_MATCHER_BUNDLE=data/learned-matcher/bundle/v20` (schema/2).

fn thresholds() {
    #{
        track: 0.812,
        artist: 0.976,
        release: 0.994,
        release_group: 0.902,
    }
}

// Cross-Encoder calibrated thresholds (overridden by bundle manifest.json if readable).
fn ce_merge_threshold() { 0.70 }
fn ce_relate_threshold() { 0.866 }
fn ce_defer_floor() { 0.50 }
fn ce_dir_margin() { 0.25 }

// Stage-1 GBDT nomination floor to reach the Cross-Encoder on tracks.
fn gbd_nominate_floor() { 0.30 }

fn head_main() { 1 }
fn head_relation() { 2 }
fn head_cross() { 4 }

fn init() {
    let ctx = #{};
    try {
        ctx = open_matcher();
    } catch (err) {
        throw "match.v20.rhai: matcher unavailable: " + err;
    }
    import "jev" as jev;
    ctx.jev = jev::open(if "lib" in ctx { ctx.lib } else { () });
    let csv_path = env_var("MUSICLIB_MATCH_CSV");
    if csv_path != "" {
        try {
            import "csv" as csv;
            ctx.csv = file_create(csv_path);
            ctx.csv.write_line(csv::row(csv_header()));
        } catch (err) {
            print("match.v20.rhai: no CSV: " + err);
        }
    }
    ctx
}

fn has_matcher(ctx) { type_of(ctx) == "map" && "h" in ctx }

fn open_matcher() {
    if !ffi_available() {
        throw "match.v20.rhai needs musiclib built with --features ffi";
    }
    let env_lib = env_var("MUSICLIB_INFERENCE_LIB");
    let candidates = if env_lib != "" { [env_lib] } else { [] };
    candidates += ["./libinference.so", "../target/release/libinference.so", "libinference.so"];
    let lib = ();
    let opened = false;
    for path in candidates {
        try { lib = ffi::open(path); opened = true; break; } catch (err) {}
    }
    if !opened { throw "libinference.so not found"; }

    let free_str = lib.func("inference_free_string", "void", ["ptr"]);
    let m = #{
        lib: lib,
        open:          lib.func("inference_matcher_open", "ptr", ["str"]),
        last_error:    lib.func("inference_matcher_last_error", "str", []),
        n_outputs:     lib.func("inference_matcher_n_outputs", "i64", ["ptr"]),
        output_name:   lib.func("inference_matcher_output_name", "str", ["ptr", "i64"]),
        put_facts:     lib.func("inference_matcher_put_facts", "i32", ["ptr", "str"]),
        missing:       lib.func("inference_matcher_missing", "str", ["ptr", "str"]).freed_by(free_str),
        score:         lib.func("inference_matcher_score", "i32", ["ptr", "str", "str", "str", "ptr"]),
        prepare:       lib.func("inference_matcher_prepare", "i32", ["ptr", "str", "ptr"]),
        score_views:   lib.func("inference_matcher_score_views", "i32", ["ptr", "i64", "i64", "i64", "ptr"]),
        embed_batch:   lib.func("inference_matcher_embed_batch", "i32", ["ptr", "ptr", "u64", "ptr", "ptr"]),
        encoder_id:    lib.func("inference_matcher_encoder_id", "str", ["ptr"]).freed_by(free_str),
        entry_text:    lib.func("inference_matcher_entry_text", "str", ["ptr", "str", "str", "str"]).freed_by(free_str),
        translit_keys: lib.func("inference_matcher_translit_keys", "str", ["ptr", "str"]).freed_by(free_str),
        free_floats:   lib.func("inference_free_float_array", "void", ["ptr", "u64"]),
    };

    let bundle = env_var("MUSICLIB_MATCHER_BUNDLE");
    if bundle == "" { bundle = "data/learned-matcher/bundle/v20"; }
    let h = m.open.invoke([bundle]);
    if h.is_null() {
        throw "inference_matcher_open(" + bundle + "): " + m.last_error.invoke();
    }
    m.h = h;

    let n = m.n_outputs.invoke([h]);
    let col = #{};
    for i in 0..n { col[m.output_name.invoke([h, i])] = i; }
    for need in ["p_same", "p_related", "p_sibling", "p_unrelated", "guard",
                 "title_regime", "exact_core_any", "artist_conflict"] {
        if !(need in col) { throw "v20 bundle missing required output: " + need; }
    }
    let ce_kinds = [];
    for i in 0..n {
        let name = m.output_name.invoke([h, i]);
        if name.starts_with("ce_p_kind_") { ce_kinds.push([name.sub_string(10), i]); }
    }
    m.has_ce = "ce_p_same" in col;
    m.n = n;
    m.col = col;
    m.ce_kinds = ce_kinds;
    m.thresholds = thresholds();
    m.ce_t_merge = ce_merge_threshold();
    m.ce_t_relate = ce_relate_threshold();

    // Load calibrated Cross-Encoder thresholds from manifest.json if present
    try {
        let manifest = parse_json(read_text(bundle + "/manifest.json"));
        if "cross_encoder_thresholds" in manifest && type_of(manifest.cross_encoder_thresholds) == "map" {
            let ct = manifest.cross_encoder_thresholds;
            if "merge" in ct { m.ce_t_merge = ct.merge; }
            if "relate" in ct { m.ce_t_relate = ct.relate; }
        }
    } catch {}
    m
}

fn destroy(ctx) {
    if has_matcher(ctx) {
        ctx.lib.func("inference_matcher_close", "void", ["ptr"]).invoke([ctx.h]);
    }
    if type_of(ctx) == "map" && "jev" in ctx {
        import "jev" as jev;
        jev::close(ctx.jev);
    }
}

fn feed_missing(ctx, pairs_json) {
    let s = ctx.missing.invoke([ctx.h, pairs_json]);
    if s == () { throw "inference_matcher_missing: " + ctx.last_error.invoke(); }
    let missing = parse_json(s);
    if missing.len() == 0 { return; }
    let facts = pair_facts_json(missing);
    if type_of(facts) != "string" { throw "pair_facts_json unavailable"; }
    if ctx.put_facts.invoke([ctx.h, facts]) != 0 {
        throw "inference_matcher_put_facts: " + ctx.last_error.invoke();
    }
}

fn prepare(ctx, entries) {
    if !has_matcher(ctx) { return entries.map(|e| ()); }
    let pairs = [];
    let items = [];
    for e in entries {
        pairs += e.pairs;
        items.push([e.entry_type, e.pairs]);
    }
    feed_missing(ctx, to_json(pairs));
    let n = entries.len();
    let out = ffi::buf(8 * n);
    if ctx.prepare.invoke([ctx.h, to_json(items), out]) != 0 {
        throw "inference_matcher_prepare: " + ctx.last_error.invoke();
    }
    ffi::read_i64(out, n)
}

fn score(ctx, a, b, heads) {
    let out = ffi::buf(8 * ctx.n);
    if type_of(a.prepared) == "i64" && type_of(b.prepared) == "i64" {
        if ctx.score_views.invoke([ctx.h, a.prepared, b.prepared, heads, out]) != 0 {
            throw "inference_matcher_score_views: " + ctx.last_error.invoke();
        }
    } else {
        let ja = to_json(a.pairs);
        let jb = to_json(b.pairs);
        let rc = ctx.score.invoke([ctx.h, a.entry_type, ja, jb, out]);
        if rc == 2 {
            feed_missing(ctx, ja);
            feed_missing(ctx, jb);
            rc = ctx.score.invoke([ctx.h, a.entry_type, ja, jb, out]);
        }
        if rc != 0 { throw "inference_matcher_score: " + ctx.last_error.invoke(); }
    }
    ffi::read_f64(out, ctx.n)
}

fn phase(ctx) { if type_of(ctx) == "map" && "phase" in ctx { ctx.phase } else { "" } }

fn decide(ctx, a, b) {
    let v = judge(ctx, a, b);
    if "csv" in ctx && (v.verdict == "distinct" || phase(ctx) == "edition") { emit_row(ctx, a, b, v); }
    v
}

fn is_generic_track_title(t) {
    re_is_match("(?i)^\\s*(opening|ending|overture:?|bonus ?track|ボーナストラック|intro|outro|interlude|prologue|epilogue|skit|untitled|unknown|track ?[0-9]+)\\s*$", t)
}

fn is_stem_title(t) {
    re_is_match("(?i)(_stem\\b|\\bstem\\)|minus ?one|multitrack|ステム|パラデータ)", t)
}

fn has_version_or_cover_tag(t) {
    re_is_match("(?i)(covered by|\\bcover\\b|カバー|歌ってみた|\\bfeat\\.?|instrumental|\\binst\\b|off ?vocal|karaoke|カラオケ|remix|リミックス|\\blive\\b|ライブ|acoustic|アコースティック|arrange|アレンジ|ver\\.|version|バージョン|_stem\\b|\\bstem\\)|minus ?one)", t)
}

fn judge(ctx, a, b) {
    if a.entry_type != b.entry_type || !has_matcher(ctx) { return distinct(); }
    let o = score(ctx, a, b, head_main());
    let c = ctx.col;
    let p_same = o[c.p_same];
    let p_rel = o[c.p_related];
    let p_sib = o[c.p_sibling];
    let p_unr = o[c.p_unrelated];
    let guard = o[c.guard] > 0.0 || (a.entry_type == "track" && (is_generic_track_title(a.title) || is_generic_track_title(b.title)));
    let exact_core = o[c.exact_core_any] > 0.5;
    let regime = o[c.title_regime]; // 0 = EXACT_CORE, 1 = SAME_SCRIPT_MISMATCH, 2 = CROSS_SCRIPT_UNRESOLVED
    let artist_conflict = o[c.artist_conflict] > 0.5;
    let threshold = if a.entry_type in ctx.thresholds { ctx.thresholds[a.entry_type] } else { 1.0 };

    // Non-track types: clean v20 GBDT + Jev on DEFER (unchanged contract)
    if a.entry_type != "track" {
        if p_same >= threshold {
            if guard { return defer(p_same, "v20: generic or placeholder name"); }
            return merge(p_same, "learned v20");
        }
        let best_other = if p_rel > p_sib { p_rel } else { p_sib };
        if p_unr > best_other { best_other = p_unr; }
        if p_same > best_other { return defer(p_same, "v20: same leads below threshold"); }
        return distinct();
    }

    // ── TRACKS: Pass 1 (Identity) & Pass 2 (Edition) ────────────────────────
    let ph = phase(ctx);

    // Stem / minus-one guard: never merge a stem/minus-one track with a vocal/different stem
    let stem_a = is_stem_title(a.title);
    let stem_b = is_stem_title(b.title);
    if (stem_a || stem_b) && a.title != b.title {
        if ph != "edition" {
            return distinct();
        }
    }

    // Stage-1 fast rejection: if GBDT strongly says unrelated or sibling, stop early
    let rel_nom_floor = if exact_core { 0.45 } else { 0.60 };
    if p_same < gbd_nominate_floor() && p_rel < rel_nom_floor {
        return distinct();
    }

    // Cheap deterministic edition-trap check (reused before CE in both Pass 1 & Pass 2)
    let edition_blocked = (regime == 1.0 && artist_conflict)
        || (regime == 1.0 && o[c.is_strict_substring] > 0.5 && o[c.unmatched_kanji_max] >= 2.0);

    // Pass 1 fast path:
    // (a) Same-release exact-core track with no position, marker, or artist conflict:
    //     the Cross-Encoder cannot see release membership, so trust same_release
    //     whenever GBDT agrees same leads (recovers YouTube OLAK5uy_ album tracks
    //     with dur=None that CE otherwise mistakes for cover videos).
    let same_rel = "same_release" in c && o[c.same_release] > 0.5;
    let pos_conf = "position_conflict" in c && o[c.position_conflict] > 0.5;
    let m_xor = if "m_xor_count" in c { o[c.m_xor_count] } else { 1.0 };
    if ph != "edition" && exact_core && same_rel && !pos_conf && m_xor == 0.0
       && !artist_conflict && !guard && p_same >= 0.55 && p_same >= p_rel && p_same >= p_unr {
        return merge(p_same, "learned v20 (same release exact core)");
    }

    // (b) Cross-release EXACT_CORE with no artist conflict, no guard, and no version/cover tag
    //     above merge threshold. Any pair with a version/cover/feat/instrumental/stem tag goes to CE!
    let has_vtag = has_version_or_cover_tag(a.title) || has_version_or_cover_tag(b.title);
    if ph != "edition" && exact_core && !artist_conflict && !guard && !has_vtag && p_same >= threshold {
        return merge(p_same, "learned v20 (exact core)");
    }

    // Pass 1 nomination: if edition-pass candidate only, defer Cross-Encoder work to Pass 2
    if ph == "identity" && p_same < gbd_nominate_floor() {
        if guard || edition_blocked || is_provider_siblings(a, b) { return distinct(); }
        return relate("derived_from", p_rel, "v20: nominated for cross-encoder", #{});
    }

    // Short-circuit deterministic blocks BEFORE paying for the Cross-Encoder!
    if ph == "edition" {
        if guard { return distinct(); }
        if is_provider_siblings(a, b) { return provider_distinct(); }
        if edition_blocked { return distinct(); }
        if p_rel < (if exact_core { 0.40 } else { 0.55 }) { return distinct(); }
    } else if guard && p_same < 0.70 {
        return distinct();
    }

    // Stage 2: Multi-head Track Cross-Encoder (handles all non-exact, cross-script,
    // artist-conflict, uncertain Pass-1 pairs, and EVERY surviving Pass-2 edition candidate!)
    if !ctx.has_ce {
        // Fallback if no cross_encoder loaded: never auto-commit outside exact_core
        if guard { return distinct(); }
        if ph != "edition" && p_same >= threshold { return defer(p_same, "v20: cross-encoder absent"); }
        if p_rel >= 0.5 { return defer(p_rel, "v20: cross-encoder absent"); }
        return distinct();
    }

    let ce = score(ctx, a, b, head_cross());
    let ce_same = ce[c.ce_p_same];
    let ce_rel = ce[c.ce_p_related];
    let ce_sib = ce[c.ce_p_sibling];
    let ce_unr = ce[c.ce_p_unrelated];
    let ce_pa = ce[c.ce_p_a_derived];
    let ce_pb = ce[c.ce_p_b_derived];

    if guard {
        if ph != "edition" && ce_same >= ctx.ce_t_merge {
            return defer(ce_same, "v20 ce: generic/placeholder guard");
        }
        return distinct();
    }

    // Merge decision (Pass 1 / single-pass)
    if ph != "edition" {
        let merge_bar = if exact_core { ctx.ce_t_merge } else if ctx.ce_t_merge > 0.90 { ctx.ce_t_merge } else { 0.90 };
        if ce_same >= merge_bar {
            if artist_conflict {
                return defer(ce_same, "v20 ce: artist conflict overmerge guard");
            }
            return merge(ce_same, "learned v20 cross-encoder");
        }
        if ce_same >= ce_defer_floor() && ce_same >= ce_rel && ce_same >= ce_unr {
            return defer(ce_same, "v20 ce: uncertain merge");
        }
        if ph == "identity" {
            if !edition_blocked && ce_rel >= ce_defer_floor() && ce_rel > ce_unr && ce_rel > ce_sib && !is_provider_siblings(a, b) {
                return relate("derived_from", ce_rel, "v20 ce: nominated", #{});
            }
            return distinct();
        }
    }

    // Edition decision (Pass 2 / single-pass)
    if is_provider_siblings(a, b) { return provider_distinct(); }
    if ce_unr >= ce_rel || ce_sib >= ce_rel {
        return distinct();
    }
    if ce_rel < ce_defer_floor() {
        return distinct();
    }
    if edition_blocked {
        return defer(ce_rel, "v20 ce: non-exact same-script trap");
    }
    let rel_bar = if exact_core { ctx.ce_t_relate } else if ctx.ce_t_relate > 0.94 { ctx.ce_t_relate } else { 0.94 };
    if ce_rel < rel_bar {
        return defer(ce_rel, "v20 ce: relate below calibrated threshold");
    }

    // Require clear direction from Cross-Encoder (no undirected free-slot attachment!)
    let kind = "other";
    let kind_p = -1.0;
    for k in ctx.ce_kinds {
        if ce[k[1]] > kind_p { kind = k[0]; kind_p = ce[k[1]]; }
    }
    let meta = #{};
    if kind != "other" { meta.transformation = kind; }
    if ce_pa - ce_pb > ce_dir_margin() {
        meta.derived_side = "a";
    } else if ce_pb - ce_pa > ce_dir_margin() {
        meta.derived_side = "b";
    } else if !exact_core {
        // Cross-script / non-exact undirected relate: never guess direction
        return defer(ce_rel, "v20 ce: undirected non-exact relate");
    }
    relate("derived_from", ce_rel, "learned v20 ce (" + kind + ")", meta)
}

fn provider_siblings(a, b) {
    let originals = [];
    try { originals = relation_facts(a.entry_id, b.entry_id).shared_originals; } catch {}
    originals
}
fn is_provider_siblings(a, b) { !provider_siblings(a, b).is_empty() }
fn provider_distinct() {
    let v = distinct();
    v.reason = "provider: siblings (shared original)";
    v
}

fn refine(ctx, items) {
    let out = items.map(|it| ());
    let idx = [];
    let ask = [];
    if type_of(ctx.jev) == "map" {
        for i in 0..items.len() {
            if items[i].verdict.verdict == "defer" {
                idx.push(i);
                ask.push(items[i]);
            }
        }
    }
    if !ask.is_empty() {
        import "jev" as jev;
        try {
            let answers = jev::refine_pairs(ctx.jev, ask);
            for k in 0..idx.len() {
                let it = items[idx[k]];
                let v = answers[k];
                if type_of(v) == "map" && v.verdict == "relate" && is_provider_siblings(it.a, it.b) {
                    v = provider_distinct();
                }
                out[idx[k]] = v;
            }
        } catch (err) {
            print("jev: batch failed: " + err);
        }
    }
    if "csv" in ctx {
        for i in 0..items.len() {
            let it = items[i];
            let v = if type_of(out[i]) == "()" { it.verdict } else { out[i] };
            emit_row(ctx, it.a, it.b, v);
        }
    }
    out
}

fn csv_header() {
    ["verdict", "kind", "confidence", "reason", "origin", "type", "entry_a", "title_a", "entry_b", "title_b", "phase"]
}

fn emit_row(ctx, a, b, v) {
    import "csv" as csv;
    ctx.csv.write_line(csv::row([
        v.verdict, v.kind, v.confidence, v.reason,
        if "origin" in v { v.origin } else { "heuristic" },
        a.entry_type, a.entry_id, a.title, b.entry_id, b.title, phase(ctx),
    ]));
}

fn embedding_model_id(ctx) {
    if !has_matcher(ctx) { throw "matcher unavailable"; }
    let id = ctx.encoder_id.invoke([ctx.h]);
    if id == () || id == "" { throw "matcher bundle has no encoder id"; }
    "learned-matcher:" + id
}

fn embed_text(ctx, entry) {
    if !has_matcher(ctx) || entry.entry_type != "track" { return entry.title; }
    let pj = to_json(entry.pairs);
    feed_missing(ctx, pj);
    let text = ctx.entry_text.invoke([ctx.h, entry.entry_type, entry.title, pj]);
    if text == () { throw "inference_matcher_entry_text: " + ctx.last_error.invoke(); }
    text
}

fn embed_batch(ctx, texts) {
    if !has_matcher(ctx) { throw "matcher unavailable"; }
    let n = texts.len();
    if n == 0 { return []; }
    let out_flat = ffi::buf(8);
    let out_dim = ffi::buf(8);
    let rc = ctx.embed_batch.invoke([ctx.h, ffi::cstr_array(texts), n, out_flat, out_dim]);
    if rc != 0 { throw "inference_matcher_embed_batch: " + ctx.last_error.invoke(); }
    let dim = ffi::read_i64(out_dim, 1)[0];
    let flat = ffi::read_ptr(out_flat, 0);
    let all = ffi::read_f32(flat, n * dim);
    ctx.free_floats.invoke([flat, n * dim]);
    let rows = [];
    for i in 0..n { rows.push(all.extract(i * dim, dim)); }
    rows
}

fn embed(ctx, text) {
    let r = embed_batch(ctx, [text]);
    if r.is_empty() { [] } else { r[0] }
}
