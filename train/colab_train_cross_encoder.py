"""Self-contained Colab training & export script for the Softmatch v20 Multi-Head
Track Cross-Encoder (vocab-pruned multilingual XLM-R / MiniLM, 12L).

Upload `cross_encoder_dataset.parquet` (from `export_v20_data.py`) to Colab, then run:
    pip install -q torch transformers safetensors pandas pyarrow scikit-learn
    python colab_train_cross_encoder.py \
        --data cross_encoder_dataset.parquet \
        --out cross_encoder_v20 \
        --base intfloat/multilingual-e5-small \
        --epochs 3 --batch-size 64

Exports a self-contained `cross_encoder_v20/` directory (plus `.tar.gz`):
  - `model.safetensors`: vocab-pruned XLM-R/BERT backbone + 3 linear heads
    (`cls_head.{weight,bias}` [4, H], `dir_head.{weight,bias}` [3, H], `kind_head.{weight,bias}` [7, H])
  - `config.json`, `tokenizer.json` (pruned SentencePiece tokenizer!)
  - `thresholds.json` (98%-precision calibrated `merge` and `relate` cutoffs on dev)
  - `eval_report.json` (dev metrics stratified by tier + cluster-6895 stress test)
"""

import argparse
import json
import math
import os
import random
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from sklearn.metrics import average_precision_score, classification_report
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

CLASSES = ["same", "related", "sibling", "unrelated"]
DIRS = ["a", "b", "neither"]
KINDS = ["arrangement", "cover", "edit", "instrumental", "live", "other", "remix"]


def prune_vocab_and_tokenizer(model_name: str, texts: list[str], out_dir: Path, min_count: int = 2):
    """Prune 250k XLM-R/BERT vocab down to tokens appearing in our JP+EN+ZH music corpus."""
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    # Count token IDs across corpus
    counts = Counter()
    for i in range(0, len(texts), 4096):
        enc = tok(texts[i:i + 4096], add_special_tokens=True, truncation=True, max_length=128)
        for ids in enc["input_ids"]:
            counts.update(ids)

    special_ids = set(tok.all_special_ids)
    # Keep all special tokens + ASCII/basic vocab (first 1000) + corpus tokens >= min_count
    keep_ids = sorted(
        special_ids
        | set(range(min(1000, tok.vocab_size)))
        | {tid for tid, c in counts.items() if c >= min_count}
    )
    old_to_new = {old: new for new, old in enumerate(keep_ids)}
    print(f"Vocab pruning: {tok.vocab_size:,} -> {len(keep_ids):,} tokens ({100 * len(keep_ids) / tok.vocab_size:.1f}%)")

    # Remap fast tokenizer.json in-place
    tmp_tok_dir = out_dir / "_tok_tmp"
    tmp_tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(tmp_tok_dir)
    tj_path = tmp_tok_dir / "tokenizer.json"
    tj = json.loads(tj_path.read_text())

    # Handle Unigram (XLM-R/SentencePiece) or WordPiece (BERT) vocab structures
    model_obj = tj.get("model", {})
    if model_obj.get("type") == "Unigram":
        old_vocab = model_obj["vocab"]
        model_obj["vocab"] = [old_vocab[old_id] for old_id in keep_ids]
        if "unk_id" in model_obj and model_obj["unk_id"] in old_to_new:
            model_obj["unk_id"] = old_to_new[model_obj["unk_id"]]
    elif model_obj.get("type") == "WordPiece":
        old_vocab = model_obj["vocab"]
        inv = {v: k for k, v in old_vocab.items()}
        model_obj["vocab"] = {inv[old_id]: new_id for new_id, old_id in enumerate(keep_ids) if old_id in inv}
    else:
        raise ValueError(f"Unsupported fast tokenizer model type for pruning: {model_obj.get('type')}")

    # Remap added_tokens and post_processor special token IDs
    for at in tj.get("added_tokens", []):
        if at.get("id") in old_to_new:
            at["id"] = old_to_new[at["id"]]
    pp = tj.get("post_processor") or {}
    if "special_tokens" in pp:
        for st in pp["special_tokens"].values():
            if "ids" in st:
                st["ids"] = [old_to_new[i] for i in st["ids"] if i in old_to_new]
    if "sep" in pp and isinstance(pp["sep"], list) and len(pp["sep"]) == 2 and pp["sep"][1] in old_to_new:
        pp["sep"][1] = old_to_new[pp["sep"][1]]
    if "cls" in pp and isinstance(pp["cls"], list) and len(pp["cls"]) == 2 and pp["cls"][1] in old_to_new:
        pp["cls"][1] = old_to_new[pp["cls"][1]]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False))
    from tokenizers import Tokenizer as FastTokenizer
    pruned_fast = FastTokenizer.from_file(str(out_dir / "tokenizer.json"))
    return pruned_fast, keep_ids


class MultiHeadCrossEncoder(nn.Module):
    def __init__(self, backbone_name: str, keep_ids: list[int] | None = None):
        super().__init__()
        self.config = AutoConfig.from_pretrained(backbone_name)
        self.encoder = AutoModel.from_pretrained(backbone_name, config=self.config)
        if keep_ids is not None:
            idx = torch.tensor(keep_ids, dtype=torch.long)
            old_emb = self.encoder.embeddings.word_embeddings
            new_emb = nn.Embedding(len(keep_ids), old_emb.embedding_dim, padding_idx=old_emb.padding_idx)
            with torch.no_grad():
                new_emb.weight.copy_(old_emb.weight[idx])
            self.encoder.embeddings.word_embeddings = new_emb
            self.config.vocab_size = len(keep_ids)
        h = self.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.cls_head = nn.Linear(h, len(CLASSES))
        self.dir_head = nn.Linear(h, len(DIRS))
        self.kind_head = nn.Linear(h, len(KINDS))

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # CLS token pooling (token 0)
        cls = self.drop(out.last_hidden_state[:, 0])
        return self.cls_head(cls), self.dir_head(cls), self.kind_head(cls)


class PairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, swap_aug: bool = False):
        self.a = df["text_a"].tolist()
        self.b = df["text_b"].tolist()
        self.y_cls = [CLASSES.index(x) for x in df["label"]]
        self.y_dir = [DIRS.index(x) if x in DIRS else 2 for x in df["derived"]]
        self.y_kind = [KINDS.index(x) if x in KINDS else -100 for x in df["kind"]]
        self.w = df["weight"].astype(np.float32).tolist()
        self.swap_aug = swap_aug

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        ta, tb = self.a[i], self.b[i]
        yd = self.y_dir[i]
        if self.swap_aug and random.random() < 0.5:
            ta, tb = tb, ta
            if yd == 0:
                yd = 1
            elif yd == 1:
                yd = 0
        return ta, tb, self.y_cls[i], yd, self.y_kind[i], self.w[i]


def make_collate(fast_tok, pad_id: int, max_len: int = 128):
    fast_tok.enable_truncation(max_len)
    fast_tok.no_padding()

    def collate(batch):
        pairs = [(x[0], x[1]) for x in batch]
        encs = fast_tok.encode_batch(pairs)
        L = max(len(e.ids) for e in encs)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for r, e in enumerate(encs):
            n = len(e.ids)
            ids[r, :n] = torch.tensor(e.ids, dtype=torch.long)
            mask[r, :n] = 1
        y_cls = torch.tensor([x[2] for x in batch], dtype=torch.long)
        y_dir = torch.tensor([x[3] for x in batch], dtype=torch.long)
        y_kind = torch.tensor([x[4] for x in batch], dtype=torch.long)
        w = torch.tensor([x[5] for x in batch], dtype=torch.float32)
        return ids, mask, y_cls, y_dir, y_kind, w

    return collate


@torch.no_grad()
def predict_pairs(model, fast_tok, pad_id, pairs, device, batch_size=128, sym=True):
    model.eval()
    collate = make_collate(fast_tok, pad_id)

    def run_once(ps):
        p_cls, p_dir, p_kind = [], [], []
        for i in range(0, len(ps), batch_size):
            chunk = [(a, b, 0, 2, -100, 1.0) for a, b in ps[i:i + batch_size]]
            ids, mask, *_ = collate(chunk)
            ids, mask = ids.to(device), mask.to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                lc, ld, lk = model(ids, mask)
            p_cls.append(F.softmax(lc.float(), dim=-1).cpu().numpy())
            p_dir.append(F.softmax(ld.float(), dim=-1).cpu().numpy())
            p_kind.append(F.softmax(lk.float(), dim=-1).cpu().numpy())
        return np.vstack(p_cls), np.vstack(p_dir), np.vstack(p_kind)

    c1, d1, k1 = run_once(pairs)
    if not sym:
        return c1, d1, k1
    c2, d2, k2 = run_once([(b, a) for a, b in pairs])
    c = (c1 + c2) / 2.0
    # Swap d2 columns 0 <-> 1 for antisymmetry
    d = np.stack([(d1[:, 0] + d2[:, 1]) / 2.0, (d1[:, 1] + d2[:, 0]) / 2.0, (d1[:, 2] + d2[:, 2]) / 2.0], axis=1)
    k = (k1 + k2) / 2.0
    return c, d, k


def threshold_at_precision(y_true, scores, target=0.98):
    order = np.argsort(-scores)
    yt = y_true[order]
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, len(yt) + 1)
    ok = np.where(prec >= target)[0]
    if not len(ok):
        return 0.99, 0.0
    idx = ok.max()
    return float(scores[order[idx]]), float(tp[idx] / max(yt.sum(), 1))


STRESS_PAIRS = [
    ("EXACT_TRANS_SAME", "生物学的幻想曲 | artist: 藍月なくる | dur: 210s | yr: 2024 | tag: none",
     "Seibutsugakuteki Gensoukyoku | artist: 藍月なくる | dur: 210s | yr: 2024 | tag: none", "same"),
    ("ZH_TRANS_SAME", "透明だった世界 | artist: 秦基博 | dur: 235s | yr: 2010 | tag: none",
     "曾经透明的世界 | artist: 秦基博 | dur: 236s | yr: 2010 | tag: none", "same"),
    ("TRUE_COVER", "天天天国地獄国 | artist: Aiobahn +81 | dur: 228s | yr: 2025 | tag: none",
     "天天天国地獄国 / 猫又おかゆ×戌神ころね (cover) | artist: 猫又おかゆ, 戌神ころね | dur: 229s | yr: 2025 | tag: cover,video", "related"),
    ("TRAP_6895_1", "天天天国地獄国 | artist: Aiobahn +81 | dur: 228s | yr: 2025 | tag: none",
     "学園天国 | artist: 宝鐘マリン | dur: 156s | yr: 2024 | tag: none", "unrelated"),
    ("TRAP_6895_2", "Gensoukyoku | artist: unknown | dur: 214s | yr: ? | tag: none",
     "Seibutsugakuteki Gensoukyoku | artist: 藍月なくる | dur: 210s | yr: 2024 | tag: none", "unrelated"),
    ("TRAP_6895_3", "掌の世界 | artist: unknown | dur: 230s | yr: ? | tag: none",
     "Chase The World | artist: May'n | dur: 225s | yr: 2012 | tag: none", "unrelated"),
    ("TRAP_6895_3_NM", "掌の世界 | artist: unknown | dur: ? | yr: ? | tag: none",
     "Chase The World | artist: unknown | dur: ? | yr: ? | tag: none", "unrelated"),
    ("TRAP_6895_4", "Tokidoki Sekai | artist: unknown | dur: 235s | yr: ? | tag: none",
     "曾经透明的世界 | artist: unknown | dur: 236s | yr: ? | tag: none", "unrelated"),
    ("TRAP_6895_5", "天天天国地獄国 | artist: Aiobahn +81 | dur: 228s | yr: 2025 | tag: none",
     "天国 | artist: Mrs. GREEN APPLE | dur: 245s | yr: 2025 | tag: none", "unrelated"),
    ("TRAP_MINEDIT_1", "桜風花 | artist: Artist A | dur: 240s | yr: 2020 | tag: none",
     "風花 | artist: Artist B | dur: 235s | yr: 2018 | tag: none", "unrelated"),
    ("TRAP_MINEDIT_2", "Snow | artist: Artist A | dur: 210s | yr: 2021 | tag: none",
     "Snow Fragment | artist: Artist B | dur: 212s | yr: 2022 | tag: none", "unrelated"),
    ("TRAP_INVERT", "イタズラな神様 | artist: Artist A | dur: 220s | yr: 2021 | tag: none",
     "神様のいたずら | artist: Artist B | dur: 221s | yr: 2020 | tag: none", "unrelated"),
    ("TRAP_HOMONYM", "Blue | artist: Artist A | dur: 205s | yr: 2019 | tag: none",
     "Blue | artist: Artist B | dur: 268s | yr: 2023 | tag: none", "unrelated"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="cross_encoder_v20")
    ap.add_argument("--base", default="intfloat/multilingual-e5-small")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Base: {args.base}")

    df = pd.read_parquet(args.data)
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    dv_df = df[df["split"] == "dev"].reset_index(drop=True)
    print(f"Loaded {len(tr_df):,} train / {len(dv_df):,} dev pairs")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.no_prune:
        hf_tok = AutoTokenizer.from_pretrained(args.base, use_fast=True)
        hf_tok.save_pretrained(out_dir)
        from tokenizers import Tokenizer as FastTokenizer
        fast_tok = FastTokenizer.from_file(str(out_dir / "tokenizer.json"))
        keep_ids = None
        pad_id = hf_tok.pad_token_id or 0
    else:
        all_texts = list(set(df["text_a"].tolist() + df["text_b"].tolist()))
        fast_tok, keep_ids = prune_vocab_and_tokenizer(args.base, all_texts, out_dir)
        pad_id = fast_tok.token_to_id("<pad>") or fast_tok.token_to_id("[PAD]") or 0

    model = MultiHeadCrossEncoder(args.base, keep_ids).to(device)
    collate = make_collate(fast_tok, pad_id, args.max_len)
    tr_loader = DataLoader(PairDataset(tr_df, swap_aug=True), batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate, pin_memory=(device.type == "cuda"))

    # Inverse-sqrt class weights so minority `sibling` isn't drowned out
    cc = tr_df["label"].value_counts()
    cls_w = torch.tensor([1.0 / math.sqrt(cc.get(c, 1)) for c in CLASSES], dtype=torch.float32, device=device)
    cls_w = cls_w / cls_w.mean()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(tr_loader) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.08), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for step, (ids, mask, y_cls, y_dir, y_kind, w) in enumerate(tr_loader, 1):
            ids, mask = ids.to(device), mask.to(device)
            y_cls, y_dir, y_kind, w = y_cls.to(device), y_dir.to(device), y_kind.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                lc, ld, lk = model(ids, mask)
                loss_c = (F.cross_entropy(lc, y_cls, weight=cls_w, reduction="none", label_smoothing=0.03) * w).mean()
                # Direction loss only on related pairs with known direction (or sibling -> neither)
                dir_mask = (y_cls == 1) | (y_cls == 2)
                loss_d = F.cross_entropy(ld[dir_mask], y_dir[dir_mask]) if dir_mask.any() else lc.sum() * 0.0
                kind_mask = y_kind != -100
                loss_k = F.cross_entropy(lk[kind_mask], y_kind[kind_mask]) if kind_mask.any() else lc.sum() * 0.0
                loss = loss_c + 0.5 * loss_d + 0.3 * loss_k
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += loss.item()
            if step % 200 == 0 or step == len(tr_loader):
                print(f"  ep {ep}/{args.epochs} step {step}/{len(tr_loader)} loss={tot_loss / step:.4f}")

    # Dev evaluation (symmetrized)
    dv_pairs = list(zip(dv_df["text_a"], dv_df["text_b"]))
    p_cls, p_dir, p_kind = predict_pairs(model, fast_tok, pad_id, dv_pairs, device, sym=True)
    y_true = np.array([CLASSES.index(x) for x in dv_df["label"]])
    y_pred = p_cls.argmax(1)
    print("\n=== DEV CLASSIFICATION REPORT ===")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))

    t_same, r_same = threshold_at_precision((y_true == 0).astype(int), p_cls[:, 0], 0.98)
    t_rel, r_rel = threshold_at_precision((y_true == 1).astype(int), p_cls[:, 1], 0.98)
    ap_same = float(average_precision_score(y_true == 0, p_cls[:, 0]))
    ap_rel = float(average_precision_score(y_true == 1, p_cls[:, 1]))
    print(f"MERGE  AP={ap_same:.4f} | T@P98={t_same:.4f} (recall={r_same:.4f})")
    print(f"RELATE AP={ap_rel:.4f} | T@P98={t_rel:.4f} (recall={r_rel:.4f})")

    tier_acc = {}
    for tier, part in dv_df.groupby("tier"):
        idx = part.index.to_numpy()
        acc = float((y_pred[idx] == y_true[idx]).mean())
        tier_acc[tier] = {"n": len(idx), "acc": round(acc, 4)}
        print(f"  tier {tier:26s} (n={len(idx):5d}): acc={acc:.4f}")

    # Stress test
    print("\n=== CLUSTER 6895 & MINIMAL-EDIT STRESS TEST ===")
    sp_pairs = [(a, b) for _, a, b, _ in STRESS_PAIRS]
    sc, sd, _ = predict_pairs(model, fast_tok, pad_id, sp_pairs, device, sym=True)
    stress_out = []
    for (name, _, _, want), pc, pd_ in zip(STRESS_PAIRS, sc, sd):
        got = CLASSES[int(pc.argmax())]
        ok = "PASS" if got == want else "FAIL"
        print(f"  [{ok}] {name:16s} want={want:9s} got={got:9s} | p={np.round(pc, 3).tolist()} dir={np.round(pd_, 2).tolist()}")
        stress_out.append({"name": name, "want": want, "got": got, "p": pc.tolist(), "dir": pd_.tolist()})

    # Export safetensors + config + thresholds
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(out_dir / "model.safetensors"))
    model.config.save_pretrained(out_dir)
    (out_dir / "thresholds.json").write_text(json.dumps({
        "merge": t_same,
        "relate": t_rel,
        "direction_margin": 0.25,
        "classes": CLASSES,
        "dirs": DIRS,
        "kinds": KINDS,
    }, indent=2))
    (out_dir / "eval_report.json").write_text(json.dumps({
        "base": args.base,
        "vocab_size": model.config.vocab_size,
        "ap_same": ap_same,
        "ap_related": ap_rel,
        "merge_t_p98": t_same,
        "merge_r_p98": r_same,
        "relate_t_p98": t_rel,
        "relate_r_p98": r_rel,
        "tier_acc": tier_acc,
        "stress_test": stress_out,
    }, indent=2, ensure_ascii=False))

    # Clean tmp & pack tar.gz for easy download from Colab
    import shutil
    shutil.rmtree(out_dir / "_tok_tmp", ignore_errors=True)
    tar_path = Path(f"{args.out}.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir, arcname="cross_encoder")
    print(f"\nExported bundle -> {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
