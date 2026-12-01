"""1:1 Python mirror of `inference/src/matcher/translit.rs`.

Supports calling `libinference.so`'s `inference_matcher_to_kana` (Vibrato IPADIC)
when available for bit-for-bit Rust<->Python parity, falling back gracefully to
kana-only romaji when no shared library is loaded (e.g. inside Colab).
"""

import ctypes
import re
import unicodedata
from pathlib import Path

import features as F
from features import artist_core, core_title

STOPWORDS = {
    "the", "a", "an", "of", "in", "to", "and", "for", "on", "at", "by",
    "の", "は", "が", "を", "に", "へ", "と", "で",
}

DIGRAPHS = {
    ("キ", "ャ"): "kya", ("キ", "ュ"): "kyu", ("キ", "ョ"): "kyo",
    ("シ", "ャ"): "sha", ("シ", "ュ"): "shu", ("シ", "ョ"): "sho", ("シ", "ェ"): "she",
    ("チ", "ャ"): "cha", ("チ", "ュ"): "chu", ("チ", "ョ"): "cho", ("チ", "ェ"): "che",
    ("ニ", "ャ"): "nya", ("ニ", "ュ"): "nyu", ("ニ", "ョ"): "nyo",
    ("ヒ", "ャ"): "hya", ("ヒ", "ュ"): "hyu", ("ヒ", "ョ"): "hyo",
    ("ミ", "ャ"): "mya", ("ミ", "ュ"): "myu", ("ミ", "ョ"): "myo",
    ("リ", "ャ"): "rya", ("リ", "ュ"): "ryu", ("リ", "ョ"): "ryo",
    ("ギ", "ャ"): "gya", ("ギ", "ュ"): "gyu", ("ギ", "ョ"): "gyo",
    ("ジ", "ャ"): "ja",  ("ジ", "ュ"): "ju",  ("ジ", "ョ"): "jo",  ("ジ", "ェ"): "je",
    ("ヂ", "ャ"): "ja",  ("ヂ", "ュ"): "ju",  ("ヂ", "ョ"): "jo",
    ("ビ", "ャ"): "bya", ("ビ", "ュ"): "byu", ("ビ", "ョ"): "byo",
    ("ピ", "ャ"): "pya", ("ピ", "ュ"): "pyu", ("ピ", "ョ"): "pyo",
    ("テ", "ィ"): "ti",  ("デ", "ィ"): "di",  ("テ", "ュ"): "tyu", ("デ", "ュ"): "dyu",
    ("ト", "ゥ"): "tu",  ("ド", "ゥ"): "du",
    ("フ", "ァ"): "fa",  ("フ", "ィ"): "fi",  ("フ", "ェ"): "fe",  ("フ", "ォ"): "fo", ("フ", "ュ"): "fyu",
    ("ウ", "ィ"): "wi",  ("ウ", "ェ"): "we",  ("ウ", "ォ"): "wo",
    ("ヴ", "ァ"): "va",  ("ヴ", "ィ"): "vi",  ("ヴ", "ェ"): "ve",  ("ヴ", "ォ"): "vo", ("ヴ", "ュ"): "vyu",
    ("ツ", "ァ"): "tsa", ("ツ", "ィ"): "tsi", ("ツ", "ェ"): "tse", ("ツ", "ォ"): "tso",
    ("イ", "ェ"): "ye",
}

MONOGRAPHS = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
    "サ": "sa", "シ": "shi", "ス": "su", "セ": "se", "ソ": "so",
    "タ": "ta", "チ": "chi", "ツ": "tsu", "テ": "te", "ト": "to",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "ヒ": "hi", "フ": "fu", "ヘ": "he", "ホ": "ho",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo",
    "ヤ": "ya", "ユ": "yu", "ヨ": "yo",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro",
    "ワ": "wa", "ヰ": "wi", "ヱ": "we", "ヲ": "wo", "ン": "n",
    "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go",
    "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
    "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do",
    "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po",
    "ヴ": "vu",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o",
    "ャ": "ya", "ュ": "yu", "ョ": "yo", "ヮ": "wa",
}

MACRON_MAP = str.maketrans({
    "ā": "a", "â": "a", "à": "a", "á": "a", "ä": "a",
    "ī": "i", "î": "i", "ì": "i", "í": "i", "ï": "i",
    "ū": "u", "û": "u", "ù": "u", "ú": "u", "ü": "u",
    "ē": "e", "ê": "e", "è": "e", "é": "e", "ë": "e",
    "ō": "o", "ô": "o", "ò": "o", "ó": "o", "ö": "o",
})


def is_kanji(c: str) -> bool:
    o = ord(c)
    return (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF)


def has_kanji(s: str) -> bool:
    return any(is_kanji(c) for c in s)


def is_katakana(c: str) -> bool:
    o = ord(c)
    return (0x30A1 <= o <= 0x30FA) or c == "ー"


def is_katakana_heavy(s: str) -> bool:
    kata = total = 0
    for c in s:
        if c.isalnum() or c == "ー":
            total += 1
            if is_katakana(c):
                kata += 1
    return total >= 2 and kata * 2 >= total and not has_kanji(s)


def is_latin_only(s: str) -> bool:
    has_ascii = False
    for c in s:
        if F.CJK.search(c):
            return False
        if "a" <= c.lower() <= "z":
            has_ascii = True
    return has_ascii


def hira_to_kata(c: str) -> str:
    o = ord(c)
    return chr(o + 0x60) if 0x3041 <= o <= 0x3096 else c


def kana_to_romaji(s: str) -> str:
    chars = [hira_to_kata(c) for c in unicodedata.normalize("NFKC", s)]
    out = []
    i = 0
    geminate = False
    while i < len(chars):
        c = chars[i]
        if c == "ッ":
            geminate = True
            i += 1
            continue
        if c == "ー":
            if out and out[-1][-1:] in "aeiou":
                out.append(out[-1][-1])
            i += 1
            continue
        rom = None
        step = 1
        if i + 1 < len(chars):
            rom = DIGRAPHS.get((c, chars[i + 1]))
            if rom is not None:
                step = 2
        if rom is None:
            rom = MONOGRAPHS.get(c)
        if rom is not None:
            if geminate:
                if rom[0].isascii() and rom[0].isalpha() and rom[0] not in "aeiou":
                    out.append(rom[0])
                geminate = False
            out.append(rom)
            i += step
        else:
            geminate = False
            out.append(c.lower())
            i += 1
    return "".join(out)


def fold_romaji(s: str) -> str:
    nfkc = unicodedata.normalize("NFKC", s).translate(MACRON_MAP)
    t = "".join(c.lower() for c in nfkc if c.isascii() and c.isalnum())
    for a, b in (
        ("tch", "tt"), ("cch", "tt"),
        ("shi", "si"), ("chi", "ti"), ("tsu", "tu"),
        ("sha", "sya"), ("shu", "syu"), ("sho", "syo"),
        ("cha", "tya"), ("chu", "tyu"), ("cho", "tyo"),
        ("jya", "zya"), ("jyu", "zyu"), ("jyo", "zyo"),
        ("ja", "zya"), ("ju", "zyu"), ("jo", "zyo"),
        ("dzi", "zi"), ("dzu", "zu"), ("ji", "zi"),
        ("fu", "hu"), ("wo", "o"),
        ("ou", "o"), ("oo", "o"), ("uu", "u"), ("aa", "a"), ("ii", "i"), ("ee", "e"),
    ):
        t = t.replace(a, b)
    for a, b in (("oo", "o"), ("uu", "u"), ("aa", "a"), ("ii", "i"), ("ee", "e")):
        while a in t:
            t = t.replace(a, b)
    return t


def phonetic_key(s: str):
    if is_katakana_heavy(s):
        raw = kana_to_romaji(s)
    elif is_latin_only(s):
        raw = unicodedata.normalize("NFKC", s).lower()
    else:
        return None
    t = "".join(c for c in raw if c.isascii() and c.isalpha())
    if not t:
        return None
    for a, b in (
        ("ph", "h"), ("th", "s"), ("sh", "s"), ("ch", "t"), ("ck", "k"),
        ("qu", "kw"), ("sc", "s"), ("x", "ks"),
        ("ce", "se"), ("ci", "si"), ("cy", "si"), ("c", "k"),
        ("v", "b"), ("f", "h"), ("l", "r"), ("j", "z"), ("q", "k"),
        ("ar", "a"), ("er", "e"), ("ir", "i"), ("or", "o"), ("ur", "u"),
    ):
        t = t.replace(a, b)
    skel = []
    prev = ""
    for idx, c in enumerate(t):
        keep = (idx == 0) or (c not in "aeiouyw")
        if keep and c != prev:
            skel.append(c)
            prev = c
    res = "".join(skel)
    return res if len(res) >= 4 else None


_SKIP_DUAL = {
    "another story", "original", "music video", "official music video",
    "official video", "cover", "live", "instrumental", "off vocal",
    "short ver", "full ver", "tv size",
}


def dual_segments(raw_name: str, artist_cores: set):
    out = []

    def push(cand: str):
        c = core_title(cand)
        if not c or c in _SKIP_DUAL:
            return
        ac = artist_core(c)
        if ac and ac in artist_cores:
            return
        if c not in out:
            out.append(c)

    for o, cl in (("「", "」"), ("『", "』")):
        rest = raw_name
        while o in rest:
            s = rest.find(o)
            before = rest[:s].strip()
            allow_quote = (not before) or before.endswith(("】", "]", "/", "／", ":", "："))
            after = rest[s + 1:]
            e = after.find(cl)
            if e < 0:
                break
            if allow_quote:
                push(after[:e])
            rest = after[e + 1:]

    normalized = F.norm(raw_name)
    for sep in ("=", "/", "|"):
        if sep in normalized:
            for part in normalized.split(sep):
                push(part)
    for sep in (" - ", "〜", "~"):
        if sep in normalized:
            idx = normalized.find(sep)
            head = normalized[:idx].strip()
            tail = normalized[idx + len(sep):].strip().rstrip("-").strip()
            if head and tail and (bool(F.CJK.search(head)) != bool(F.CJK.search(tail))):
                push(head)
                push(tail)

    if " -" in normalized:
        idx = normalized.find(" -")
        head = normalized[:idx].strip()
        tail = normalized[idx + 2:].strip().rstrip("-").strip()
        if head and tail and (bool(F.CJK.search(head)) != bool(F.CJK.search(tail))):
            push(head)
            push(tail)
    return out


def levenshtein(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1] + [0] * len(b)
        for j, cb in enumerate(b):
            curr[j + 1] = min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb))
        prev = curr
    return prev[-1]


def compact_alnum(s: str) -> str:
    return "".join(c for c in s if c.isalnum())


def kanji_set(s: str) -> set:
    return {c for c in s if is_kanji(c)}


def is_token_order_inverted(ta: list, tb: list) -> bool:
    if len(ta) < 2 or len(tb) < 2:
        return False
    sa, sb = set(ta), set(tb)
    inter = len(sa & sb)
    if inter < 2 or inter / len(sa | sb) < 0.6:
        return False
    return [t for t in ta if t in sb] != [t for t in tb if t in sa]


class RustTransliterator:
    """Thin ctypes bridge to `libinference.so` for exact Vibrato IPADIC readings."""

    def __init__(self, lib_path=None, bundle_dir=None):
        self._lib = None
        self._h = None
        self._cache = {}
        if lib_path and bundle_dir and Path(lib_path).exists() and Path(bundle_dir).exists():
            lib = ctypes.CDLL(str(lib_path))
            lib.inference_matcher_open.argtypes = [ctypes.c_char_p]
            lib.inference_matcher_open.restype = ctypes.c_void_p
            lib.inference_matcher_close.argtypes = [ctypes.c_void_p]
            lib.inference_matcher_to_kana.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.inference_matcher_to_kana.restype = ctypes.c_void_p
            lib.inference_free_string.argtypes = [ctypes.c_void_p]
            h = lib.inference_matcher_open(str(bundle_dir).encode())
            if h:
                self._lib = lib
                self._h = h

    def close(self):
        if self._lib and self._h:
            self._lib.inference_matcher_close(self._h)
            self._h = None

    def to_kana(self, text: str) -> str:
        nfkc = unicodedata.normalize("NFKC", text)
        if not self._h or not has_kanji(nfkc):
            return nfkc
        if nfkc in self._cache:
            return self._cache[nfkc]
        ptr = self._lib.inference_matcher_to_kana(self._h, nfkc.encode("utf-8"))
        if not ptr:
            return nfkc
        try:
            res = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8")
        finally:
            self._lib.inference_free_string(ptr)
        self._cache[nfkc] = res
        return res

    def romaji_key(self, text: str) -> str:
        return fold_romaji(kana_to_romaji(self.to_kana(text)))

    def content_tokens(self, core: str, artist_cores: set) -> list:
        if not core:
            return []
        return [
            t for t in re.split(r"[\s\W_]+", F.norm(core))
            if t and t not in STOPWORDS and artist_core(t) not in artist_cores
        ]
