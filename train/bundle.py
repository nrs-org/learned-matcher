"""Assemble the runtime bundle the inference cdylib loads (`inference_matcher_open`).

    uv run python bundle.py [--model v17 --rel rel-v8] [--out DIR]

Default output: data/learned-matcher/bundle/<model>/
  manifest.json                     names, thresholds, kinds, output layout
  model.txt                         main 4-class LightGBM model
  kind.txt direction.txt structure.txt kinds.json   relation heads
  encoder/{config.json,tokenizer.json,model.safetensors}
  encoder/model-f16.gguf            the same encoder for llama.cpp (GPU backend)
"""

import argparse
import json
import shutil
from pathlib import Path

from features import DATA
from gguf_export import export as export_gguf

OUT = DATA / "learned-matcher"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="v17")
    ap.add_argument("--rel", default="rel-v8")
    ap.add_argument("--cross-encoder", default="", help="Optional cross_encoder/ dir (v20 bundle/2)")
    ap.add_argument("--ipadic", default="", help="Optional Vibrato system.dic.zst (v20 bundle/2)")
    ap.add_argument("--out")
    args = ap.parse_args()
    mdir, rdir = OUT / "models" / args.model, OUT / "models" / args.rel
    out = OUT / "bundle" / args.model if args.out is None else Path(args.out)
    (out / "encoder").mkdir(parents=True, exist_ok=True)
    shutil.copy(mdir / "model.txt", out / "model.txt")
    for f in ("kind.txt", "direction.txt", "structure.txt", "kinds.json"):
        shutil.copy(rdir / f, out / f)
    for f in ("config.json", "tokenizer.json", "model.safetensors"):
        shutil.copy(OUT / "encoder" / f, out / "encoder" / f)
    export_gguf(out / "encoder", out / "encoder" / "model-f16.gguf")
    kinds = json.loads((rdir / "kinds.json").read_text())

    is_v2 = bool(args.cross_encoder or args.ipadic)
    outputs = ["p_same", "p_related", "p_sibling", "p_unrelated", "guard",
               "p_sibling_structure", "p_a_derived"] + [f"p_kind_{k}" for k in kinds]
    if is_v2:
        outputs += ["title_regime", "exact_core_any", "artist_conflict",
                    "unmatched_tok_max", "unmatched_kanji_max", "is_strict_substring",
                    "same_release", "position_conflict", "m_xor_count"]
    if args.ipadic:
        ip_dst = out / "ipadic"
        ip_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(args.ipadic), ip_dst / "system.dic.zst")
    ce_thresholds = None
    if args.cross_encoder:
        ce_src = Path(args.cross_encoder)
        ce_dst = out / "cross_encoder"
        ce_dst.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "tokenizer.json", "model.safetensors", "thresholds.json"):
            if (ce_src / f).exists():
                shutil.copy(ce_src / f, ce_dst / f)
        if (ce_src / "thresholds.json").exists():
            ce_thresholds = json.loads((ce_src / "thresholds.json").read_text())
        outputs += [
            "ce_p_same", "ce_p_related", "ce_p_sibling", "ce_p_unrelated",
            "ce_p_a_derived", "ce_p_b_derived", "ce_p_dir_neither",
            "ce_p_kind_arrangement", "ce_p_kind_cover", "ce_p_kind_edit",
            "ce_p_kind_instrumental", "ce_p_kind_live", "ce_p_kind_other", "ce_p_kind_remix",
        ]

    manifest = {
        "schema": "musiclib-learned-matcher-bundle/2" if is_v2 else "musiclib-learned-matcher-bundle/1",
        "model": args.model,
        "rel": args.rel,
        "facts_schema": "musiclib-pair-facts/1",
        "encoder": "gbnam8/jp-music-title-encoder (v7-L6), 256-dim, truncation 48",
        "classes": ["same", "related", "sibling", "unrelated"],
        "kinds": kinds,
        "thresholds": json.loads((mdir / "thresholds.json").read_text()),
        "cross_encoder_thresholds": ce_thresholds,
        "outputs": outputs,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {out} (schema={'v2' if is_v2 else 'v1'}, {len(outputs)} outputs)")


if __name__ == "__main__":
    main()
