"""Generate paired contrastive translation positives + minimal-edit negatives.

For each sampled real song title A from `musiclib.db` (excluding held-out eval
entries), prompts an LLM in batches of 20 titles to produce:
  - 1-2 faithful cross-script translations / bilingual subtitle variants (B+) -> `same` & `related(cover)`
  - 2-3 adversarial minimal-edit *different* song titles (B-): 1-kanji/1-word
    add/remove/substitute, prefix/suffix, or word-order inversion -> `unrelated`

Supports any OpenAI-compatible endpoint (`OPENAI_API_KEY`, OpenRouter, local
vLLM/llama-server) OR Google Gemini (`GEMINI_API_KEY`), with a hard `--budget-usd`
spend cap (default $4.00) and `--dry-run`.

Usage:
    uv run python synth_contrastive.py --dry-run
    OPENAI_API_KEY=... uv run python synth_contrastive.py --model gpt-4o-mini --n-anchors 6000 --budget-usd 4.00
    GEMINI_API_KEY=... uv run python synth_contrastive.py --provider gemini --model gemini-2.5-flash --n-anchors 8000 --budget-usd 4.00
"""

import argparse
import json
import os
import random
import sqlite3
import time
import urllib.request
from collections import Counter
from pathlib import Path

import features as F
from export_v20_data import format_track_card, load_held_out, split_bucket
from paths import DATA

DEFAULT_DB = Path.home() / ".local/share/musiclib-rs/musiclib.db"
V20_DIR = DATA / "learned-matcher/v20"

SYSTEM_PROMPT = """You generate contrastive training data for a Japanese/English/Chinese music title matching model.
For each input song title, output a JSON array with one object per input item:
{
  "idx": <int>,
  "translations": ["<faithful translation in EN/ZH/JP or bilingual dual title>"],
  "hard_negatives": ["<plausible DIFFERENT song title with 1-word/1-kanji add, swap, prefix/suffix, or inverted word order>"]
}
Rules:
- `translations` (ALWAYS 2 items): MUST mean the EXACT same song title in another language (JP->EN and JP->ZH, or EN->JP and EN->ZH) or natural bilingual form ("Title = Translation"). Never alter the meaning.
- `hard_negatives` (2-3 items): MUST look lexically or semantically very close (e.g. adding 1 kanji/word like '風花'->'桜風花', 'Snow'->'Snow Fragment', swapping 1 word like 'Born This Way'->'Born For This', inverting order like 'Me & You'->'You and Me', or sharing only a motif like '掌の世界'->'Chase The World') while clearly naming a DIFFERENT song.
- CRITICAL: NEVER put version/edition markers like (Acoustic), (Live), (Remix), (Instrumental), (Cover), (Edit), (Short), (Ver.), (Demo), or articles-only tweaks like 'Ordinary World'->'An Ordinary World' in `hard_negatives`!
Output ONLY valid JSON (an array), no markdown fences."""


def sample_anchors(db_path: Path, held_eids: set, n_anchors: int, seed: int):
    rng = random.Random(seed)
    lib = F.Library(str(db_path))
    eids = [eid for eid, t in lib.type_of.items() if t == "track" and eid not in held_eids]
    rng.shuffle(eids)
    jp_anchors, en_anchors = [], []
    seen = set()
    jp_target = int(n_anchors * 0.75)
    en_target = n_anchors - jp_target
    for eid in eids:
        v = lib.view(lib.entry_pairs.get(eid, []), "track")
        if not v.names:
            continue
        title = v.names[0][1].strip()
        core = F.core_title(title)
        if not core or len(core) < 2 or len(core) > 40 or core in seen:
            continue
        # Skip tracks whose own title is heavily decorated with version markers
        if F.markers([title])[0]:
            continue
        seen.add(core)
        artists = sorted(v.artist_names)[:2] or ["Unknown Artist"]
        durs = [d / 1000.0 for d in sorted(v.durations)[:1]] or [220.0]
        yrs = sorted(v.years)[:1]
        item = (eid, title, artists, durs, yrs)
        if F.CJK.search(core):
            if len(jp_anchors) < jp_target:
                jp_anchors.append(item)
        else:
            if len(en_anchors) < en_target:
                en_anchors.append(item)
        if len(jp_anchors) >= jp_target and len(en_anchors) >= en_target:
            break
    anchors = jp_anchors + en_anchors
    rng.shuffle(anchors)
    return anchors


def call_openai_compat(base_url: str, api_key: str, model: str, user_msg: str):
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "temperature": 0.7,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        resp = json.loads(r.read())
    txt = resp["choices"][0]["message"]["content"]
    usage = resp.get("usage", {})
    return txt, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


def call_gemini(api_key: str, model: str, user_msg: str):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": {"temperature": 0.7, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        resp = json.loads(r.read())
    txt = resp["candidates"][0]["content"]["parts"][0]["text"]
    um = resp.get("usageMetadata", {})
    return txt, um.get("promptTokenCount", 0), um.get("candidatesTokenCount", 0)


def parse_json_array(txt: str):
    txt = txt.strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--v20-dir", default=str(V20_DIR))
    ap.add_argument("--out", default=str(V20_DIR / "synth_contrastive.jsonl"))
    ap.add_argument("--provider", choices=["openrouter", "openai", "gemini"], default="openrouter")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--in-price-per-m", type=float, default=None)
    ap.add_argument("--out-price-per-m", type=float, default=None)
    ap.add_argument("--n-anchors", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--budget-usd", type=float, default=4.00)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    defaults = {
        "openrouter": ("https://openrouter.ai/api/v1", "google/gemini-2.5-flash", 0.30, 2.50, "OPENROUTER_API_KEY"),
        "openai": ("https://api.openai.com/v1", "gpt-4o-mini", 0.15, 0.60, "OPENAI_API_KEY"),
        "gemini": ("", "gemini-2.5-flash", 0.30, 2.50, "GEMINI_API_KEY"),
    }
    d_url, d_model, d_in, d_out, env_key = defaults[args.provider]
    if not args.base_url:
        args.base_url = d_url
    if not args.model:
        args.model = d_model
    if args.in_price_per_m is None:
        args.in_price_per_m = d_in
    if args.out_price_per_m is None:
        args.out_price_per_m = d_out

    v20 = Path(args.v20_dir)
    held_eids, _ = load_held_out(v20)
    anchors = sample_anchors(Path(args.db), held_eids, args.n_anchors, args.seed)
    n_batches = (len(anchors) + args.batch_size - 1) // args.batch_size
    est_in = n_batches * 600
    est_out = n_batches * 1800
    est_cost = est_in / 1e6 * args.in_price_per_m + est_out / 1e6 * args.out_price_per_m
    print(f"Sampled {len(anchors)} anchor titles ({n_batches} batches of {args.batch_size})")
    print(f"Expected generated pairs: ~{len(anchors) * 4} | Est. cost ({args.provider}/{args.model}): ~${est_cost:.2f} (cap: ${args.budget_usd:.2f})")
    if args.dry_run:
        print("Sample anchors:", [a[1] for a in anchors[:8]])
        return

    if not os.environ.get("SSL_CERT_FILE") and Path("/etc/ssl/certs/ca-certificates.crt").exists():
        os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"
    if not os.environ.get(env_key):
        for env_p in [
            Path(__file__).resolve().parent.parent / ".env",
            Path(__file__).resolve().parent.parent.parent / "musiclib-rs/.env",
        ]:
            if env_p.exists():
                for line in env_p.read_text().splitlines():
                    if line.startswith(f"{env_key}="):
                        os.environ[env_key] = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
    api_key = os.environ.get(env_key, "")
    if not api_key:
        raise RuntimeError(f"Set {env_key} in environment or in learned-matcher/.env (or musiclib-rs/.env)")

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tot_in = tot_out = 0
    counts = Counter()

    from concurrent.futures import ThreadPoolExecutor

    batches = [anchors[b:b + args.batch_size] for b in range(0, len(anchors), args.batch_size)]

    def run_batch(batch_idx_and_data):
        b_idx, batch = batch_idx_and_data
        user_msg = json.dumps([{"idx": i, "title": x[1], "artist": x[2][0]} for i, x in enumerate(batch)], ensure_ascii=False)
        for attempt in range(4):
            try:
                if args.provider == "gemini":
                    txt, pin, pout = call_gemini(api_key, args.model, user_msg)
                else:
                    txt, pin, pout = call_openai_compat(args.base_url, api_key, args.model, user_msg)
                return batch, parse_json_array(txt), pin, pout
            except Exception as e:
                print(f"  batch {b_idx} attempt {attempt + 1} failed: {e}")
                time.sleep(2 ** attempt)
        return batch, None, 0, 0

    with out_path.open("w") as f:
        for chunk_start in range(0, len(batches), args.concurrency * 2):
            cost = tot_in / 1e6 * args.in_price_per_m + tot_out / 1e6 * args.out_price_per_m
            if cost >= args.budget_usd:
                print(f"Reached budget cap ${cost:.3f} >= ${args.budget_usd:.2f}; stopping.")
                break
            chunk = [(chunk_start + i, b) for i, b in enumerate(batches[chunk_start:chunk_start + args.concurrency * 2])]
            with ThreadPoolExecutor(args.concurrency) as ex:
                results = list(ex.map(run_batch, chunk))

            for batch, items, pin, pout in results:
                tot_in += pin
                tot_out += pout
                if not isinstance(items, list):
                    continue
                for obj in items:
                    idx = obj.get("idx")
                    if not isinstance(idx, int) or not (0 <= idx < len(batch)):
                        continue
                    eid, title, artists, durs, yrs = batch[idx]
                    sp = split_bucket(f"eid-{eid}")
                    card_a = format_track_card([title], artists, durs, yrs)

                    for tr in (obj.get("translations") or [])[:2]:
                        tr = str(tr).strip()
                        if not tr or tr == title:
                            continue
                        card_same = format_track_card([tr], artists, [durs[0] + rng.uniform(-1.5, 1.5)], yrs)
                        f.write(json.dumps({
                            "text_a": card_a, "text_b": card_same,
                            "title_a": title, "title_b": tr,
                            "label": "same", "derived": "neither", "kind": "",
                            "tier": "synth_trans_same", "split": sp, "weight": 1.3,
                        }, ensure_ascii=False) + "\n")
                        counts["same"] += 1
                        if rng.random() < 0.35:
                            card_cov = format_track_card([f"{tr} (Cover)"], ["Independent Cover"], [durs[0] + rng.uniform(-12, 15)], yrs)
                            f.write(json.dumps({
                                "text_a": card_a, "text_b": card_cov,
                                "title_a": title, "title_b": f"{tr} (Cover)",
                                "label": "related", "derived": "b", "kind": "cover",
                                "tier": "synth_trans_cover", "split": sp, "weight": 1.1,
                            }, ensure_ascii=False) + "\n")
                            counts["related"] += 1

                    for neg in (obj.get("hard_negatives") or [])[:3]:
                        neg = str(neg).strip()
                        if not neg or neg == title:
                            continue
                        # Guard: reject any LLM-generated negative that accidentally uses version markers or matches core title
                        if F.markers([neg])[0] or F.core_title(neg) == F.core_title(title):
                            continue
                        neg_artists = artists if rng.random() < 0.3 else ["Other Artist"]
                        neg_dur = [durs[0] + rng.uniform(-3, 3)] if rng.random() < 0.35 else [durs[0] + rng.choice([-65, -35, 40, 80])]
                        card_neg = format_track_card([neg], neg_artists, neg_dur, yrs)
                        f.write(json.dumps({
                            "text_a": card_a, "text_b": card_neg,
                            "title_a": title, "title_b": neg,
                            "label": "unrelated", "derived": "neither", "kind": "",
                            "tier": "synth_minedit_neg", "split": sp, "weight": 1.5,
                        }, ensure_ascii=False) + "\n")
                        counts["unrelated"] += 1
            f.flush()
            done_b = min(chunk_start + len(chunk), len(batches))
            cost = tot_in / 1e6 * args.in_price_per_m + tot_out / 1e6 * args.out_price_per_m
            print(f"  [batches {done_b}/{len(batches)}] cost=${cost:.3f} counts={dict(counts)}")

    cost = tot_in / 1e6 * args.in_price_per_m + tot_out / 1e6 * args.out_price_per_m
    print(f"\nDone. Wrote {sum(counts.values())} contrastive pairs -> {out_path} (spend: ${cost:.3f})")


if __name__ == "__main__":
    main()
