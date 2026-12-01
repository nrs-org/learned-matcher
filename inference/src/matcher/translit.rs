//! Deterministic Japanese transliteration (`vibrato` + IPADIC), katakana↔English
//! phonetic skeletons, dual-title segment splitting, and "alarming diff" features.
//!
//! Used by both `features.rs` (decider features) and `musiclib-rs` blocking
//! (via `inference_matcher_translit_keys`), eliminating train/serve drift.

use std::collections::HashSet;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use unicode_normalization::UnicodeNormalization;

use super::text::{artist_core, core_title, has_cjk, norm};

/// Runtime transliterator backed by an optional Vibrato IPADIC dictionary.
/// Without a dictionary (e.g. legacy v19 bundles), degrades gracefully to
/// kana-only romaji conversion.
#[derive(Clone, Default)]
pub struct Transliterator {
    tok: Option<Arc<vibrato::Tokenizer>>,
}

impl Transliterator {
    pub fn kana_only() -> Self {
        Self { tok: None }
    }

    pub fn load(zst_path: &Path) -> Result<Self> {
        let file = File::open(zst_path)
            .with_context(|| format!("opening IPADIC {}", zst_path.display()))?;
        let decoder = zstd::stream::read::Decoder::new(BufReader::new(file))
            .with_context(|| format!("decoding zstd {}", zst_path.display()))?;
        let dict = vibrato::Dictionary::read(decoder)
            .with_context(|| format!("reading vibrato dict {}", zst_path.display()))?;
        let tok = vibrato::Tokenizer::new(dict);
        Ok(Self {
            tok: Some(Arc::new(tok)),
        })
    }

    /// Try loading `ipadic/system.dic.zst` or `system.dic.zst` from a bundle dir.
    pub fn load_optional(bundle_dir: &Path) -> Result<Self> {
        for rel in [
            "ipadic/system.dic.zst",
            "system.dic.zst",
            "../ipadic/system.dic.zst",
        ] {
            let p = bundle_dir.join(rel);
            if p.exists() {
                return Self::load(&p);
            }
        }
        Ok(Self::kana_only())
    }

    pub fn has_dict(&self) -> bool {
        self.tok.is_some()
    }

    /// Convert Japanese text (kanji + kana) to katakana reading via IPADIC.
    /// Non-Japanese spans pass through unchanged.
    pub fn to_kana(&self, text: &str) -> String {
        let nfkc: String = text.nfkc().collect();
        let Some(tok) = &self.tok else {
            return nfkc;
        };
        if !has_kanji(&nfkc) {
            return nfkc;
        }
        let mut worker = tok.new_worker();
        worker.reset_sentence(&nfkc);
        worker.tokenize();
        let mut out = String::with_capacity(nfkc.len() * 2);
        for t in worker.token_iter() {
            let surf = t.surface();
            if !has_kanji(surf) {
                out.push_str(surf);
                continue;
            }
            // IPADIC CSV: pos,sub1,sub2,sub3,ctype,cform,base,reading,pron
            let reading = t
                .feature()
                .split(',')
                .nth(7)
                .filter(|r| !r.is_empty() && *r != "*");
            match reading {
                Some(r) => out.push_str(r),
                None => out.push_str(surf),
            }
        }
        out
    }

    /// Canonical folded romaji for either Japanese text (kanji/kana) or Latin romaji.
    pub fn romaji_key(&self, text: &str) -> String {
        let kana = self.to_kana(text);
        let romaji = kana_to_romaji(&kana);
        fold_romaji(&romaji)
    }

    /// Content tokens of a normalized core title, stripping particles/articles
    /// and credited artist tokens. Uses IPADIC morphological tokens when the
    /// core contains Japanese characters and a dict is loaded.
    pub fn content_tokens(&self, core: &str, artist_cores: &HashSet<String>) -> Vec<String> {
        if core.is_empty() {
            return Vec::new();
        }
        if has_cjk(core)
            && let Some(tok) = &self.tok
        {
            let mut worker = tok.new_worker();
            worker.reset_sentence(core);
            worker.tokenize();
            let mut out = Vec::new();
            for t in worker.token_iter() {
                let pos = t.feature().split(',').next().unwrap_or("");
                if matches!(pos, "助詞" | "助動詞" | "記号") {
                    continue;
                }
                let s = norm(t.surface());
                if s.is_empty() || is_stopword(&s) || artist_cores.contains(&artist_core(&s)) {
                    continue;
                }
                out.push(s);
            }
            if !out.is_empty() {
                return out;
            }
        }
        core.split(|c: char| !c.is_alphanumeric())
            .map(norm)
            .filter(|t| !t.is_empty() && !is_stopword(t) && !artist_cores.contains(&artist_core(t)))
            .collect()
    }

    /// Blocking keys (romaji + katakana-phonetic) for a raw title.
    pub fn blocking_keys(&self, raw_title: &str) -> Vec<String> {
        let empty = HashSet::new();
        let mut keys = Vec::new();
        let mut seen = HashSet::new();
        let mut push = |prefix: &str, k: String, min_len: usize| {
            if k.len() >= min_len {
                let full = format!("{prefix}:{k}");
                if seen.insert(full.clone()) {
                    keys.push(full);
                }
            }
        };
        let mut segs = dual_segments(raw_title, &empty);
        let c = core_title(raw_title);
        if !c.is_empty() && !segs.contains(&c) {
            segs.insert(0, c);
        }
        for seg in segs {
            let rk = self.romaji_key(&seg);
            push("rm", rk, 3);
            if let Some(pk) = phonetic_key(&seg) {
                push("ph", pk, 4);
            }
        }
        keys
    }
}

fn is_stopword(s: &str) -> bool {
    matches!(
        s,
        "the"
            | "a"
            | "an"
            | "of"
            | "in"
            | "to"
            | "and"
            | "for"
            | "on"
            | "at"
            | "by"
            | "の"
            | "は"
            | "が"
            | "を"
            | "に"
            | "へ"
            | "と"
            | "で"
    )
}

pub fn is_kanji(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c)
}

pub fn has_kanji(s: &str) -> bool {
    s.chars().any(is_kanji)
}

pub fn is_kana(c: char) -> bool {
    ('\u{3040}'..='\u{309F}').contains(&c) || ('\u{30A0}'..='\u{30FF}').contains(&c)
}

pub fn is_katakana(c: char) -> bool {
    ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー'
}

pub fn is_katakana_heavy(s: &str) -> bool {
    let mut kata = 0usize;
    let mut total = 0usize;
    for c in s.chars() {
        if c.is_alphanumeric() || c == 'ー' {
            total += 1;
            if is_katakana(c) {
                kata += 1;
            }
        }
    }
    total >= 2 && kata * 2 >= total && !has_kanji(s)
}

pub fn is_latin_only(s: &str) -> bool {
    let mut has_ascii_alpha = false;
    for c in s.chars() {
        if has_cjk(&c.to_string()) {
            return false;
        }
        if c.is_ascii_alphabetic() {
            has_ascii_alpha = true;
        }
    }
    has_ascii_alpha
}

/// Hiragana → Katakana (after NFKC).
fn hira_to_kata(c: char) -> char {
    let u = c as u32;
    if (0x3041..=0x3096).contains(&u) {
        char::from_u32(u + 0x60).unwrap_or(c)
    } else {
        c
    }
}

/// Convert hiragana/katakana spans to modified Hepburn romaji; ASCII passes through.
pub fn kana_to_romaji(s: &str) -> String {
    let chars: Vec<char> = s.nfkc().map(hira_to_kata).collect();
    let mut out = String::with_capacity(chars.len() * 2);
    let mut i = 0;
    let mut geminate = false;
    while i < chars.len() {
        let c = chars[i];
        if c == 'ッ' {
            geminate = true;
            i += 1;
            continue;
        }
        if c == 'ー' {
            // Extend previous vowel if any (later folded by fold_romaji).
            if let Some(last) = out.chars().last()
                && matches!(last, 'a' | 'i' | 'u' | 'e' | 'o')
            {
                out.push(last);
            }
            i += 1;
            continue;
        }
        let mut matched: Option<(&'static str, usize)> = None;
        if i + 1 < chars.len() {
            matched = digraph_romaji(c, chars[i + 1]).map(|r| (r, 2));
        }
        if matched.is_none() {
            matched = monograph_romaji(c).map(|r| (r, 1));
        }
        if let Some((rom, step)) = matched {
            if geminate {
                if let Some(first) = rom.chars().next()
                    && first.is_ascii_alphabetic()
                    && !matches!(first, 'a' | 'i' | 'u' | 'e' | 'o')
                {
                    out.push(first);
                }
                geminate = false;
            }
            out.push_str(rom);
            i += step;
        } else {
            geminate = false;
            for lc in c.to_lowercase() {
                out.push(lc);
            }
            i += 1;
        }
    }
    out
}

fn digraph_romaji(a: char, b: char) -> Option<&'static str> {
    Some(match (a, b) {
        ('キ', 'ャ') => "kya",
        ('キ', 'ュ') => "kyu",
        ('キ', 'ョ') => "kyo",
        ('シ', 'ャ') => "sha",
        ('シ', 'ュ') => "shu",
        ('シ', 'ョ') => "sho",
        ('シ', 'ェ') => "she",
        ('チ', 'ャ') => "cha",
        ('チ', 'ュ') => "chu",
        ('チ', 'ョ') => "cho",
        ('チ', 'ェ') => "che",
        ('ニ', 'ャ') => "nya",
        ('ニ', 'ュ') => "nyu",
        ('ニ', 'ョ') => "nyo",
        ('ヒ', 'ャ') => "hya",
        ('ヒ', 'ュ') => "hyu",
        ('ヒ', 'ョ') => "hyo",
        ('ミ', 'ャ') => "mya",
        ('ミ', 'ュ') => "myu",
        ('ミ', 'ョ') => "myo",
        ('リ', 'ャ') => "rya",
        ('リ', 'ュ') => "ryu",
        ('リ', 'ョ') => "ryo",
        ('ギ', 'ャ') => "gya",
        ('ギ', 'ュ') => "gyu",
        ('ギ', 'ョ') => "gyo",
        ('ジ', 'ャ') => "ja",
        ('ジ', 'ュ') => "ju",
        ('ジ', 'ョ') => "jo",
        ('ジ', 'ェ') => "je",
        ('ヂ', 'ャ') => "ja",
        ('ヂ', 'ュ') => "ju",
        ('ヂ', 'ョ') => "jo",
        ('ビ', 'ャ') => "bya",
        ('ビ', 'ュ') => "byu",
        ('ビ', 'ョ') => "byo",
        ('ピ', 'ャ') => "pya",
        ('ピ', 'ュ') => "pyu",
        ('ピ', 'ョ') => "pyo",
        ('テ', 'ィ') => "ti",
        ('デ', 'ィ') => "di",
        ('テ', 'ュ') => "tyu",
        ('デ', 'ュ') => "dyu",
        ('ト', 'ゥ') => "tu",
        ('ド', 'ゥ') => "du",
        ('フ', 'ァ') => "fa",
        ('フ', 'ィ') => "fi",
        ('フ', 'ェ') => "fe",
        ('フ', 'ォ') => "fo",
        ('フ', 'ュ') => "fyu",
        ('ウ', 'ィ') => "wi",
        ('ウ', 'ェ') => "we",
        ('ウ', 'ォ') => "wo",
        ('ヴ', 'ァ') => "va",
        ('ヴ', 'ィ') => "vi",
        ('ヴ', 'ェ') => "ve",
        ('ヴ', 'ォ') => "vo",
        ('ヴ', 'ュ') => "vyu",
        ('ツ', 'ァ') => "tsa",
        ('ツ', 'ィ') => "tsi",
        ('ツ', 'ェ') => "tse",
        ('ツ', 'ォ') => "tso",
        ('イ', 'ェ') => "ye",
        _ => return None,
    })
}

fn monograph_romaji(c: char) -> Option<&'static str> {
    Some(match c {
        'ア' => "a",
        'イ' => "i",
        'ウ' => "u",
        'エ' => "e",
        'オ' => "o",
        'カ' => "ka",
        'キ' => "ki",
        'ク' => "ku",
        'ケ' => "ke",
        'コ' => "ko",
        'サ' => "sa",
        'シ' => "shi",
        'ス' => "su",
        'セ' => "se",
        'ソ' => "so",
        'タ' => "ta",
        'チ' => "chi",
        'ツ' => "tsu",
        'テ' => "te",
        'ト' => "to",
        'ナ' => "na",
        'ニ' => "ni",
        'ヌ' => "nu",
        'ネ' => "ne",
        'ノ' => "no",
        'ハ' => "ha",
        'ヒ' => "hi",
        'フ' => "fu",
        'ヘ' => "he",
        'ホ' => "ho",
        'マ' => "ma",
        'ミ' => "mi",
        'ム' => "mu",
        'メ' => "me",
        'モ' => "mo",
        'ヤ' => "ya",
        'ユ' => "yu",
        'ヨ' => "yo",
        'ラ' => "ra",
        'リ' => "ri",
        'ル' => "ru",
        'レ' => "re",
        'ロ' => "ro",
        'ワ' => "wa",
        'ヰ' => "wi",
        'ヱ' => "we",
        'ヲ' => "wo",
        'ン' => "n",
        'ガ' => "ga",
        'ギ' => "gi",
        'グ' => "gu",
        'ゲ' => "ge",
        'ゴ' => "go",
        'ザ' => "za",
        'ジ' => "ji",
        'ズ' => "zu",
        'ゼ' => "ze",
        'ゾ' => "zo",
        'ダ' => "da",
        'ヂ' => "ji",
        'ヅ' => "zu",
        'デ' => "de",
        'ド' => "do",
        'バ' => "ba",
        'ビ' => "bi",
        'ブ' => "bu",
        'ベ' => "be",
        'ボ' => "bo",
        'パ' => "pa",
        'ピ' => "pi",
        'プ' => "pu",
        'ペ' => "pe",
        'ポ' => "po",
        'ヴ' => "vu",
        'ァ' => "a",
        'ィ' => "i",
        'ゥ' => "u",
        'ェ' => "e",
        'ォ' => "o",
        'ャ' => "ya",
        'ュ' => "yu",
        'ョ' => "yo",
        'ヮ' => "wa",
        _ => return None,
    })
}

/// Fold Hepburn / Kunrei / Nihon-shiki / macrons / long vowels into one canonical
/// compact ASCII romaji key.
pub fn fold_romaji(s: &str) -> String {
    let mut ascii = String::with_capacity(s.len());
    for c in s.nfkc() {
        let mapped = match c {
            'ā' | 'â' | 'à' | 'á' | 'ä' => Some('a'),
            'ī' | 'î' | 'ì' | 'í' | 'ï' => Some('i'),
            'ū' | 'û' | 'ù' | 'ú' | 'ü' => Some('u'),
            'ē' | 'ê' | 'è' | 'é' | 'ë' => Some('e'),
            'ō' | 'ô' | 'ò' | 'ó' | 'ö' => Some('o'),
            _ if c.is_ascii_alphanumeric() => Some(c.to_ascii_lowercase()),
            _ => None,
        };
        if let Some(m) = mapped {
            ascii.push(m);
        }
    }
    let mut t = ascii;
    for (from, to) in [
        ("tch", "tt"),
        ("cch", "tt"),
        ("shi", "si"),
        ("chi", "ti"),
        ("tsu", "tu"),
        ("sha", "sya"),
        ("shu", "syu"),
        ("sho", "syo"),
        ("cha", "tya"),
        ("chu", "tyu"),
        ("cho", "tyo"),
        ("jya", "zya"),
        ("jyu", "zyu"),
        ("jyo", "zyo"),
        ("ja", "zya"),
        ("ju", "zyu"),
        ("jo", "zyo"),
        ("dzi", "zi"),
        ("dzu", "zu"),
        ("ji", "zi"),
        ("fu", "hu"),
        ("wo", "o"),
        ("ou", "o"),
        ("oo", "o"),
        ("uu", "u"),
        ("aa", "a"),
        ("ii", "i"),
        ("ee", "e"),
    ] {
        t = t.replace(from, to);
    }
    // Second pass for chained long vowels (e.g. "oou" -> "oo" -> "o").
    for (from, to) in [
        ("oo", "o"),
        ("uu", "u"),
        ("aa", "a"),
        ("ii", "i"),
        ("ee", "e"),
    ] {
        while t.contains(from) {
            t = t.replace(from, to);
        }
    }
    t
}

/// Shared coarse phonetic skeleton for Katakana loanwords <-> English titles.
/// Returns `Some` only when `s` is katakana-heavy OR Latin-only and skeleton len >= 4.
pub fn phonetic_key(s: &str) -> Option<String> {
    let raw = if is_katakana_heavy(s) {
        kana_to_romaji(s)
    } else if is_latin_only(s) {
        s.nfkc().collect::<String>().to_ascii_lowercase()
    } else {
        return None;
    };
    let mut t = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c.is_ascii_alphabetic() {
            t.push(c);
        }
    }
    if t.is_empty() {
        return None;
    }
    // English/katakana loanword consonant normalization
    for (from, to) in [
        ("ph", "h"),
        ("th", "s"),
        ("sh", "s"),
        ("ch", "t"),
        ("ck", "k"),
        ("qu", "kw"),
        ("sc", "s"),
        ("x", "ks"),
        ("ce", "se"),
        ("ci", "si"),
        ("cy", "si"),
        ("c", "k"),
        ("v", "b"),
        ("f", "h"),
        ("l", "r"),
        ("j", "z"),
        ("q", "k"),
        // Katakana loanword trailing/post-vocalic 'r' drops (e.g. bear -> bea, star -> sta)
        ("ar", "a"),
        ("er", "e"),
        ("ir", "i"),
        ("or", "o"),
        ("ur", "u"),
    ] {
        t = t.replace(from, to);
    }
    // Keep only consonants (and leading vowel if string starts with vowel), collapse repeats
    let mut skel = String::with_capacity(t.len());
    let mut prev = '\0';
    for (idx, c) in t.chars().enumerate() {
        let keep = idx == 0 || !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'w');
        if keep && c != prev {
            skel.push(c);
            prev = c;
        }
    }
    (skel.len() >= 4).then_some(skel)
}

/// Extract bilingual / dual-title segments from a raw title (excluding empty segments
/// and segments matching credited artist names).
pub fn dual_segments(raw_name: &str, artist_cores: &HashSet<String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |cand: &str| {
        let c = core_title(cand);
        if c.is_empty() {
            return;
        }
        // Skip generic subtitle/edition suffixes that collide across unrelated songs
        if matches!(
            c.as_str(),
            "another story"
                | "original"
                | "music video"
                | "official music video"
                | "official video"
                | "cover"
                | "live"
                | "instrumental"
                | "off vocal"
                | "short ver"
                | "full ver"
                | "tv size"
        ) {
            return;
        }
        let ac = artist_core(&c);
        if !ac.is_empty() && artist_cores.contains(&ac) {
            return;
        }
        if !out.contains(&c) {
            out.push(c);
        }
    };

    // 1. Quoted JP title inside 「...」 or 『...』 ONLY when preceded by empty text,
    //    a bracketed artist/channel tag (【...】), or a separator (/, ：, :), e.g.
    //    `【La prière】「それは世界を越えて」Music Video`, NOT when embedded inside
    //    a live-event subtitle like `ブレス・ユア・ブレス-初音ミク「マジカルミライ」10th-`.
    for (open, close) in [('「', '」'), ('『', '』')] {
        let mut rest = raw_name;
        while let Some(s) = rest.find(open) {
            let before = rest[..s].trim();
            let allow_quote = before.is_empty()
                || before.ends_with('】')
                || before.ends_with(']')
                || before.ends_with('/')
                || before.ends_with('／')
                || before.ends_with(':')
                || before.ends_with('：');
            let after = &rest[s + open.len_utf8()..];
            if let Some(e) = after.find(close) {
                if allow_quote {
                    push(&after[..e]);
                }
                rest = &after[e + close.len_utf8()..];
            } else {
                break;
            }
        }
    }

    // 2. Bilingual / dual-title separators:
    //    - Explicit equivalence / splitters (`=`, `/`, `|`)
    //    - Dash / tilde (` - `, `〜`, `~`, ` -sub-`) ONLY when the two halves are
    //      cross-script (one CJK, one Latin), e.g. `Daylight -デイライト-`, so
    //      same-script subtitles (`Song A -another story-` vs `Song B -another story-`)
    //      never falsely collide as `dual_segment_exact`.
    let normalized = norm(raw_name);
    for sep in ["=", "/", "|"] {
        if normalized.contains(sep) {
            for part in normalized.split(sep) {
                push(part);
            }
        }
    }
    for sep in [" - ", "〜", "~"] {
        if let Some(idx) = normalized.find(sep) {
            let head = normalized[..idx].trim();
            let tail = normalized[idx + sep.len()..]
                .trim()
                .trim_end_matches('-')
                .trim();
            if !head.is_empty() && !tail.is_empty() && (has_cjk(head) != has_cjk(tail)) {
                push(head);
                push(tail);
            }
        }
    }

    // 3. Trailing "-sub-" pattern like "Daylight -デイライト-" (cross-script only)
    if let Some(idx) = normalized.find(" -") {
        let head = normalized[..idx].trim();
        let tail = normalized[idx + 2..].trim().trim_end_matches('-').trim();
        if !head.is_empty() && !tail.is_empty() && (has_cjk(head) != has_cjk(tail)) {
            push(head);
            push(tail);
        }
    }

    out
}

/// Character-level Levenshtein distance (compact, bounded for title lengths).
pub fn levenshtein(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    if av.is_empty() {
        return bv.len();
    }
    if bv.is_empty() {
        return av.len();
    }
    let mut prev: Vec<usize> = (0..=bv.len()).collect();
    let mut curr = vec![0usize; bv.len() + 1];
    for (i, &ca) in av.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bv.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bv.len()]
}

pub fn compact_alnum(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).collect()
}

pub fn kanji_set(s: &str) -> HashSet<char> {
    s.chars().filter(|&c| is_kanji(c)).collect()
}

/// Check if two token sequences have high overlap (>=2 shared, Jacc >= 0.6)
/// but appear in different order ("Me & You" vs "You and Me", "イタズラな神様" vs "神様のいたずら").
pub fn is_token_order_inverted(ta: &[String], tb: &[String]) -> bool {
    if ta.len() < 2 || tb.len() < 2 {
        return false;
    }
    let sa: HashSet<&String> = ta.iter().collect();
    let sb: HashSet<&String> = tb.iter().collect();
    let inter = sa.intersection(&sb).count();
    if inter < 2 {
        return false;
    }
    let union = sa.len() + sb.len() - inter;
    if (inter as f64 / union as f64) < 0.6 {
        return false;
    }
    let seq_a: Vec<&String> = ta.iter().filter(|t| sb.contains(t)).collect();
    let seq_b: Vec<&String> = tb.iter().filter(|t| sa.contains(t)).collect();
    seq_a != seq_b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn romaji_and_phonetic_matching() {
        let tr = Transliterator::kana_only();
        assert_eq!(tr.romaji_key("わたがし"), tr.romaji_key("Watagashi"));
        assert_eq!(
            fold_romaji("Seibutsugakuteki Gensoukyoku"),
            fold_romaji("seibutsugakutekigensokyoku")
        );
        assert_eq!(phonetic_key("ラストシーン"), phonetic_key("last scene"));
        assert_eq!(phonetic_key("クラッシュ"), phonetic_key("CRASH"));
        assert_eq!(
            phonetic_key("トーキョーテディベア"),
            phonetic_key("Tokyo Teddy Bear")
        );
    }

    #[test]
    fn dual_segment_extraction() {
        let empty = HashSet::new();
        let s1 = dual_segments("ふたりの異変＝俩人的异状", &empty);
        assert!(s1.contains(&"ふたりの異変".to_owned()));
        let s2 = dual_segments(
            "【La prière】「それは世界を越えて」Music Video【棗いつき】",
            &empty,
        );
        assert!(s2.contains(&"それは世界を越えて".to_owned()));
        let s3 = dual_segments("Daylight -デイライト-", &empty);
        assert!(s3.contains(&"daylight".to_owned()));
        assert!(s3.contains(&"デイライト".to_owned()));
    }

    #[test]
    fn inversion_and_substring_signals() {
        let a = vec!["me".into(), "you".into()];
        let b = vec!["you".into(), "me".into()];
        assert!(is_token_order_inverted(&a, &b));
        assert_eq!(levenshtein("天天天国地獄国", "天天天国地獄"), 1);
    }

    #[test]
    fn ipadic_kanji_transliteration_if_present() {
        let dict = Path::new(
            "/home/ayaneso/dev/nrs-org/musiclib-rs/data/learned-matcher/ipadic/system.dic.zst",
        );
        if !dict.exists() {
            return;
        }
        let tr = Transliterator::load(dict).expect("load IPADIC");
        assert_eq!(
            tr.romaji_key("生物学的幻想曲"),
            tr.romaji_key("Seibutsugakuteki Gensoukyoku")
        );
        assert_eq!(
            tr.romaji_key("透明だった世界"),
            tr.romaji_key("Toumei Datta Sekai")
        );
    }
}
