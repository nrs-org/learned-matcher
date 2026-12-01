//! Multi-head Track Cross-Encoder runtime (`cross_encoder/` inside a v20 bundle).
//!
//! Loads the vocab-pruned BERT / XLM-R model + 3 linear heads exported by
//! `train/colab_train_cross_encoder.py` (`model.safetensors`, `config.json`,
//! `tokenizer.json`) and evaluates `(A, B)` and `(B, A)` packed in a single
//! 2-sequence batch for exact symmetry on `cls_4` / `kind_7` and exact
//! antisymmetry on `dir_3`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use serde::Deserialize;
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

use super::features::View;
use super::text::{MARKER_NAMES, markers};

pub const CROSS_OUTPUTS: [&str; 14] = [
    "ce_p_same",
    "ce_p_related",
    "ce_p_sibling",
    "ce_p_unrelated",
    "ce_p_a_derived",
    "ce_p_b_derived",
    "ce_p_dir_neither",
    "ce_p_kind_arrangement",
    "ce_p_kind_cover",
    "ce_p_kind_edit",
    "ce_p_kind_instrumental",
    "ce_p_kind_live",
    "ce_p_kind_other",
    "ce_p_kind_remix",
];

#[derive(Deserialize)]
struct Config {
    #[serde(default)]
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    layer_norm_eps: f64,
    #[serde(default = "default_act")]
    hidden_act: String,
    #[serde(default)]
    pad_token_id: usize,
}

fn default_act() -> String {
    "gelu".to_owned()
}

struct Linear {
    weight: Vec<f32>,
    bias: Vec<f32>,
    n_in: usize,
    n_out: usize,
}

struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attn_out: Linear,
    attn_norm: LayerNorm,
    intermediate: Linear,
    output: Linear,
    out_norm: LayerNorm,
}

struct Weights(HashMap<String, candle_core::Tensor>);

impl Weights {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self
            .0
            .get(name)
            .with_context(|| format!("cross-encoder weight {name} missing"))?;
        if t.dims() != shape {
            bail!(
                "cross-encoder weight {name}: shape {:?}, expected {shape:?}",
                t.dims()
            );
        }
        Ok(t.flatten_all()?
            .to_dtype(candle_core::DType::F32)?
            .to_vec1()?)
    }

    fn linear(&self, prefix: &str, n_in: usize, n_out: usize) -> Result<Linear> {
        Ok(Linear {
            weight: self.get(&format!("{prefix}.weight"), &[n_out, n_in])?,
            bias: self.get(&format!("{prefix}.bias"), &[n_out])?,
            n_in,
            n_out,
        })
    }

    fn norm(&self, prefix: &str, n: usize) -> Result<LayerNorm> {
        Ok(LayerNorm {
            weight: self.get(&format!("{prefix}.weight"), &[n])?,
            bias: self.get(&format!("{prefix}.bias"), &[n])?,
        })
    }
}

impl Linear {
    fn matmul(&self, x: &[f32], rows: usize, threads: usize) -> Vec<f32> {
        let mut out = vec![0f32; rows * self.n_out];
        if rows == 0 {
            return out;
        }
        let par = if threads <= 1 {
            gemm::Parallelism::None
        } else {
            gemm::Parallelism::Rayon(threads)
        };
        unsafe {
            gemm::gemm(
                rows,
                self.n_out,
                self.n_in,
                out.as_mut_ptr(),
                1,
                self.n_out as isize,
                false,
                x.as_ptr(),
                1,
                self.n_in as isize,
                self.weight.as_ptr(),
                self.n_in as isize,
                1,
                0.0,
                1.0,
                false,
                false,
                false,
                par,
            );
        }
        out
    }

    fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.n_out];
        for (r, o) in out.iter_mut().enumerate() {
            let row = &self.weight[r * self.n_in..(r + 1) * self.n_in];
            let dot: f32 = row.iter().zip(x).map(|(a, b)| a * b).sum();
            *o = dot + self.bias[r];
        }
        out
    }
}

impl LayerNorm {
    fn apply(&self, row: &mut [f32], eps: f32) {
        let n = row.len() as f32;
        let (mut sum, mut sum2) = (0f32, 0f32);
        for &v in row.iter() {
            sum += v;
            sum2 += v * v;
        }
        let mean = sum / n;
        let var = (sum2 / n - mean * mean).max(0.0);
        let inv_std = (var + eps).sqrt().recip();
        for ((d, &w), &b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
            *d = (*d - mean) * inv_std * w + b;
        }
    }
}

fn gelu_erf(v: f32) -> f32 {
    (libm::erff(v * std::f32::consts::FRAC_1_SQRT_2) + 1.0) * 0.5 * v
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits.iter().map(|&x| ((x - max) as f64).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

pub struct CrossEncoder {
    tokenizer: Tokenizer,
    hidden: usize,
    heads: usize,
    eps: f32,
    pos_offset: usize,
    type_vocab_size: usize,
    word: Vec<f32>,
    position: Vec<f32>,
    token_type: Vec<f32>,
    emb_norm: LayerNorm,
    layers: Vec<Layer>,
    cls_head: Linear,
    dir_head: Linear,
    kind_head: Linear,
    threads: usize,
}

impl CrossEncoder {
    pub fn load(dir: &Path) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(anyhow::Error::msg)
            .context("loading cross-encoder tokenizer.json")?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 128,
                strategy: TruncationStrategy::LongestFirst,
                stride: 0,
                direction: TruncationDirection::Right,
            }))
            .map_err(anyhow::Error::msg)?;
        tokenizer.with_padding(None);

        let config: Config = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json"))
                .context("reading cross-encoder config.json")?,
        )?;
        if config.hidden_act != "gelu" {
            bail!(
                "cross-encoder hidden_act {:?} unsupported (expected \"gelu\")",
                config.hidden_act
            );
        }
        let w = Weights(
            candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu)
                .context("loading cross-encoder model.safetensors")?,
        );
        // Support both `encoder.embeddings.*` (MultiHeadCrossEncoder) and bare `embeddings.*`
        let pfx = if w
            .0
            .contains_key("encoder.embeddings.word_embeddings.weight")
        {
            "encoder."
        } else {
            ""
        };
        let (h, i) = (config.hidden_size, config.intermediate_size);
        let word_t =
            w.0.get(&format!("{pfx}embeddings.word_embeddings.weight"))
                .context("cross-encoder word_embeddings missing")?;
        let pos_t =
            w.0.get(&format!("{pfx}embeddings.position_embeddings.weight"))
                .context("cross-encoder position_embeddings missing")?;
        let (vocab, positions) = (word_t.dims()[0], pos_t.dims()[0]);
        let tt_t =
            w.0.get(&format!("{pfx}embeddings.token_type_embeddings.weight"))
                .context("cross-encoder token_type_embeddings missing")?;
        let type_vocab_size = tt_t.dims()[0];

        let layers = (0..config.num_hidden_layers)
            .map(|l| {
                let p = format!("{pfx}encoder.layer.{l}");
                Ok(Layer {
                    query: w.linear(&format!("{p}.attention.self.query"), h, h)?,
                    key: w.linear(&format!("{p}.attention.self.key"), h, h)?,
                    value: w.linear(&format!("{p}.attention.self.value"), h, h)?,
                    attn_out: w.linear(&format!("{p}.attention.output.dense"), h, h)?,
                    attn_norm: w.norm(&format!("{p}.attention.output.LayerNorm"), h)?,
                    intermediate: w.linear(&format!("{p}.intermediate.dense"), h, i)?,
                    output: w.linear(&format!("{p}.output.dense"), i, h)?,
                    out_norm: w.norm(&format!("{p}.output.LayerNorm"), h)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // RoBERTa / XLM-R position embeddings start at pad_token_id + 1 (2); BERT starts at 0.
        let is_roberta = config.model_type.contains("roberta");
        let pos_offset = if is_roberta {
            config.pad_token_id + 1
        } else {
            0
        };

        Ok(Self {
            tokenizer,
            hidden: h,
            heads: config.num_attention_heads,
            eps: config.layer_norm_eps as f32,
            pos_offset,
            type_vocab_size,
            word: w.get(
                &format!("{pfx}embeddings.word_embeddings.weight"),
                &[vocab, h],
            )?,
            position: w.get(
                &format!("{pfx}embeddings.position_embeddings.weight"),
                &[positions, h],
            )?,
            token_type: w.get(
                &format!("{pfx}embeddings.token_type_embeddings.weight"),
                &[type_vocab_size, h],
            )?,
            emb_norm: w.norm(&format!("{pfx}embeddings.LayerNorm"), h)?,
            layers,
            cls_head: w.linear("cls_head", h, 4)?,
            dir_head: w.linear("dir_head", h, 3)?,
            kind_head: w.linear("kind_head", h, 7)?,
            // Single-pair scoring may be called from rayon worker threads in softmatch;
            // keep per-call matmul parallelism modest to avoid oversubscription.
            threads: 1,
        })
    }

    pub fn load_optional(bundle_dir: &Path) -> Result<Option<Self>> {
        let dir = bundle_dir.join("cross_encoder");
        if dir.join("model.safetensors").exists() && dir.join("tokenizer.json").exists() {
            Ok(Some(Self::load(&dir)?))
        } else {
            Ok(None)
        }
    }

    /// Fast symmetric scoring: evaluates `(A, B)` first, and skips the `(B, A)`
    /// reverse pass when `(A, B)` is already clearly unrelated/sibling
    /// (`p_same < 0.20 && p_related < 0.20`), saving ~50% compute on negatives
    /// while preserving exact symmetry & antisymmetric direction on all
    /// borderline and positive candidates.
    pub fn score_pair_sym_fast(&self, text_a: &str, text_b: &str) -> Result<[f64; 14]> {
        let enc1 = self
            .tokenizer
            .encode((text_a, text_b), true)
            .map_err(anyhow::Error::msg)?;
        let cls1 = self.forward_cls(&[enc1])?;
        let c1 = softmax(&self.cls_head.forward_vec(&cls1[0]));
        let d1 = softmax(&self.dir_head.forward_vec(&cls1[0]));
        let k1 = softmax(&self.kind_head.forward_vec(&cls1[0]));

        if c1[0] < 0.20 && c1[1] < 0.20 {
            let mut out = [0.0f64; 14];
            out[..4].copy_from_slice(&c1);
            out[4..7].copy_from_slice(&d1);
            out[7..14].copy_from_slice(&k1);
            return Ok(out);
        }

        let enc2 = self
            .tokenizer
            .encode((text_b, text_a), true)
            .map_err(anyhow::Error::msg)?;
        let cls2 = self.forward_cls(&[enc2])?;
        let c2 = softmax(&self.cls_head.forward_vec(&cls2[0]));
        let d2 = softmax(&self.dir_head.forward_vec(&cls2[0]));
        let k2 = softmax(&self.kind_head.forward_vec(&cls2[0]));

        let mut out = [0.0f64; 14];
        for i in 0..4 {
            out[i] = 0.5 * (c1[i] + c2[i]);
        }
        out[4] = 0.5 * (d1[0] + d2[1]);
        out[5] = 0.5 * (d1[1] + d2[0]);
        out[6] = 0.5 * (d1[2] + d2[2]);
        for i in 0..7 {
            out[7 + i] = 0.5 * (k1[i] + k2[i]);
        }
        Ok(out)
    }

    /// Score `(text_a, text_b)` symmetrically (packing `(A, B)` and `(B, A)` in
    /// one 2-sequence forward pass), returning the 14 `CROSS_OUTPUTS` floats.
    pub fn score_pair_sym(&self, text_a: &str, text_b: &str) -> Result<[f64; 14]> {
        let encs = self
            .tokenizer
            .encode_batch(vec![(text_a, text_b), (text_b, text_a)], true)
            .map_err(anyhow::Error::msg)?;
        let cls_vecs = self.forward_cls(&encs)?;
        let c1 = softmax(&self.cls_head.forward_vec(&cls_vecs[0]));
        let c2 = softmax(&self.cls_head.forward_vec(&cls_vecs[1]));
        let d1 = softmax(&self.dir_head.forward_vec(&cls_vecs[0]));
        let d2 = softmax(&self.dir_head.forward_vec(&cls_vecs[1]));
        let k1 = softmax(&self.kind_head.forward_vec(&cls_vecs[0]));
        let k2 = softmax(&self.kind_head.forward_vec(&cls_vecs[1]));

        let mut out = [0.0f64; 14];
        for i in 0..4 {
            out[i] = 0.5 * (c1[i] + c2[i]);
        }
        // Antisymmetric direction average: d2[1] corresponds to a_derived in (B, A)
        out[4] = 0.5 * (d1[0] + d2[1]);
        out[5] = 0.5 * (d1[1] + d2[0]);
        out[6] = 0.5 * (d1[2] + d2[2]);
        for i in 0..7 {
            out[7 + i] = 0.5 * (k1[i] + k2[i]);
        }
        Ok(out)
    }

    fn forward_cls(&self, encs: &[tokenizers::Encoding]) -> Result<Vec<Vec<f32>>> {
        let seqs: Vec<(&[u32], &[u32])> = encs
            .iter()
            .map(|e| {
                let n = e.get_attention_mask().iter().filter(|&&m| m != 0).count();
                (&e.get_ids()[..n], &e.get_type_ids()[..n])
            })
            .collect();
        let mut starts = Vec::with_capacity(seqs.len());
        let mut rows = 0usize;
        for (ids, _) in &seqs {
            starts.push(rows);
            rows += ids.len();
        }
        let h = self.hidden;
        let n_pos = self.position.len() / h;
        let n_vocab = self.word.len() / h;

        let mut x = vec![0f32; rows * h];
        let mut idx = 0usize;
        for (ids, tids) in &seqs {
            if ids.len() + self.pos_offset > n_pos {
                bail!(
                    "cross-encoder input length {} exceeds max positions {n_pos}",
                    ids.len()
                );
            }
            for (p, (&id, &tid)) in ids.iter().zip(tids.iter()).enumerate() {
                if id as usize >= n_vocab {
                    bail!("cross-encoder token id {id} outside vocab {n_vocab}");
                }
                let tt_idx = (tid as usize).min(self.type_vocab_size - 1);
                let word = &self.word[id as usize * h..][..h];
                let pos = &self.position[(p + self.pos_offset) * h..][..h];
                let tt = &self.token_type[tt_idx * h..][..h];
                let row = &mut x[idx * h..(idx + 1) * h];
                for k in 0..h {
                    row[k] = (word[k] + tt[k]) + pos[k];
                }
                self.emb_norm.apply(row, self.eps);
                idx += 1;
            }
        }

        let lens: Vec<usize> = seqs.iter().map(|(ids, _)| ids.len()).collect();
        for layer in &self.layers {
            x = self.run_layer(layer, &x, rows, &lens, &starts);
        }

        // CLS token (position 0 of each sequence)
        Ok(starts
            .iter()
            .map(|&s| x[s * h..(s + 1) * h].to_vec())
            .collect())
    }

    fn run_layer(
        &self,
        l: &Layer,
        x: &[f32],
        rows: usize,
        lens: &[usize],
        starts: &[usize],
    ) -> Vec<f32> {
        let h = self.hidden;
        let t = self.threads;
        let mut q = l.query.matmul(x, rows, t);
        let mut k = l.key.matmul(x, rows, t);
        let mut v = l.value.matmul(x, rows, t);
        for (m, lin) in [(&mut q, &l.query), (&mut k, &l.key), (&mut v, &l.value)] {
            for row in m.chunks_mut(h) {
                for (a, &b) in row.iter_mut().zip(&lin.bias) {
                    *a += b;
                }
            }
        }

        let d = h / self.heads;
        let scale = (1.0 / (d as f64).sqrt()) as f32;
        let mut ctx = vec![0f32; rows * h];
        for (&n, &start) in lens.iter().zip(starts) {
            let mut probs = vec![0f32; n];
            for head in 0..self.heads {
                let col = head * d;
                for i in 0..n {
                    let qi = &q[(start + i) * h + col..][..d];
                    let mut max = f32::NEG_INFINITY;
                    for j in 0..n {
                        let kj = &k[(start + j) * h + col..][..d];
                        let s = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                        probs[j] = s;
                        max = max.max(s);
                    }
                    let mut sum = 0f32;
                    for p in &mut probs {
                        *p = (*p - max).exp();
                        sum += *p;
                    }
                    let out = &mut ctx[(start + i) * h + col..][..d];
                    for (j, &p) in probs.iter().enumerate() {
                        let p = p / sum;
                        let vj = &v[(start + j) * h + col..][..d];
                        for (o, &vv) in out.iter_mut().zip(vj) {
                            *o += p * vv;
                        }
                    }
                }
            }
        }

        let mut a = l.attn_out.matmul(&ctx, rows, t);
        for (row, res) in a.chunks_mut(h).zip(x.chunks(h)) {
            for ((o, &b), &r) in row.iter_mut().zip(&l.attn_out.bias).zip(res) {
                *o = (*o + b) + r;
            }
            l.attn_norm.apply(row, self.eps);
        }

        let mut inter = l.intermediate.matmul(&a, rows, t);
        for row in inter.chunks_mut(l.intermediate.n_out) {
            for (o, &b) in row.iter_mut().zip(&l.intermediate.bias) {
                *o = gelu_erf(*o + b);
            }
        }

        let mut out = l.output.matmul(&inter, rows, t);
        for (row, res) in out.chunks_mut(h).zip(a.chunks(h)) {
            for ((o, &b), &r) in row.iter_mut().zip(&l.output.bias).zip(res) {
                *o = (*o + b) + r;
            }
            l.out_norm.apply(row, self.eps);
        }
        out
    }
}

/// 1:1 Rust port of `export_v20_data.py::format_track_card`.
pub fn format_track_card(v: &View) -> String {
    let mut clean_titles: Vec<&str> = Vec::new();
    for t in &v.names {
        let t = t.trim();
        if !t.is_empty() && !clean_titles.contains(&t) {
            clean_titles.push(t);
            if clean_titles.len() >= 4 {
                break;
            }
        }
    }
    let title_str = if clean_titles.is_empty() {
        "?".to_owned()
    } else {
        clean_titles.join(" / ")
    };

    let mut clean_artists: Vec<&str> = Vec::new();
    for a in &v.artist_names {
        let a = a.trim();
        if !a.is_empty() && !clean_artists.contains(&a) {
            clean_artists.push(a);
            if clean_artists.len() >= 4 {
                break;
            }
        }
    }
    let artist_str = if clean_artists.is_empty() {
        "unknown".to_owned()
    } else {
        clean_artists.join(", ")
    };

    let mut ds: Vec<i64> = v
        .durations
        .iter()
        .filter(|&&d| d > 0.0)
        .map(|&d| (d / 1000.0).round() as i64)
        .filter(|&s| s > 0)
        .collect();
    ds.sort_unstable();
    ds.dedup();
    let dur_str = match ds.as_slice() {
        [] => "?".to_owned(),
        [one] => format!("{one}s"),
        [first, .., last] => format!("{first}-{last}s"),
    };

    let mut ys: Vec<i64> = v
        .years
        .iter()
        .copied()
        .filter(|&y| (1900..=2100).contains(&y))
        .collect();
    ys.sort_unstable();
    let yr_str = ys.first().map_or_else(|| "?".to_owned(), |y| y.to_string());

    let title_owned: Vec<String> = clean_titles.iter().map(|s| (*s).to_owned()).collect();
    let (ms, named) = markers(&title_owned);
    let mut m_list: Vec<String> = ms.iter().map(|&i| MARKER_NAMES[i].to_owned()).collect();
    m_list.sort();
    if v.video_only {
        m_list.push("video".to_owned());
    }
    let mut named_sorted: Vec<&String> = named.iter().collect();
    named_sorted.sort();
    for nv in named_sorted.into_iter().take(2) {
        m_list.push(format!("ver:{nv}"));
    }
    let m_str = if m_list.is_empty() {
        "none".to_owned()
    } else {
        m_list.join(",")
    };

    format!("{title_str} | artist: {artist_str} | dur: {dur_str} | yr: {yr_str} | tag: {m_str}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_card_matches_python_format() {
        let mut v = View {
            typ: "track".into(),
            names: vec![
                "生物学的幻想曲".into(),
                "Seibutsugakuteki Gensoukyoku".into(),
            ],
            durations: vec![210_000.0],
            video_only: false,
            ..Default::default()
        };
        v.artist_names.insert("藍月なくる".into());
        v.years.insert(2024);
        assert_eq!(
            format_track_card(&v),
            "生物学的幻想曲 / Seibutsugakuteki Gensoukyoku | artist: 藍月なくる | dur: 210s | yr: 2024 | tag: none"
        );
    }

    #[test]
    fn parity_with_colab_eval_report() {
        let Ok(dir) = std::env::var("CROSS_ENCODER_TEST_DIR") else {
            return;
        };
        let dir = Path::new(&dir);
        let ce = CrossEncoder::load(dir).expect("load cross encoder");
        let report: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("eval_report.json")).expect("read eval_report"),
        )
        .expect("parse eval_report");

        let pairs = [
            (
                "EXACT_TRANS_SAME",
                "生物学的幻想曲 | artist: 藍月なくる | dur: 210s | yr: 2024 | tag: none",
                "Seibutsugakuteki Gensoukyoku | artist: 藍月なくる | dur: 210s | yr: 2024 | tag: none",
            ),
            (
                "ZH_TRANS_SAME",
                "透明だった世界 | artist: 秦基博 | dur: 235s | yr: 2010 | tag: none",
                "曾经透明的世界 | artist: 秦基博 | dur: 236s | yr: 2010 | tag: none",
            ),
            (
                "TRUE_COVER",
                "天天天国地獄国 | artist: Aiobahn +81 | dur: 228s | yr: 2025 | tag: none",
                "天天天国地獄国 / 猫又おかゆ×戌神ころね (cover) | artist: 猫又おかゆ, 戌神ころね | dur: 229s | yr: 2025 | tag: cover,video",
            ),
            (
                "TRAP_6895_1",
                "天天天国地獄国 | artist: Aiobahn +81 | dur: 228s | yr: 2025 | tag: none",
                "学園天国 | artist: 宝鐘マリン | dur: 156s | yr: 2024 | tag: none",
            ),
            (
                "TRAP_6895_2",
                "Gensoukyoku | artist: unknown | dur: 214s | yr: ? | tag: none",
                "Seibutsugakuteki Gensoukyoku | artist: 藍月なくる | dur: 210s | yr: 2024 | tag: none",
            ),
            (
                "TRAP_6895_3",
                "掌の世界 | artist: unknown | dur: 230s | yr: ? | tag: none",
                "Chase The World | artist: May'n | dur: 225s | yr: 2012 | tag: none",
            ),
            (
                "TRAP_6895_3_NM",
                "掌の世界 | artist: unknown | dur: ? | yr: ? | tag: none",
                "Chase The World | artist: unknown | dur: ? | yr: ? | tag: none",
            ),
            (
                "TRAP_6895_4",
                "Tokidoki Sekai | artist: unknown | dur: 235s | yr: ? | tag: none",
                "曾经透明的世界 | artist: unknown | dur: 236s | yr: ? | tag: none",
            ),
            (
                "TRAP_6895_5",
                "天天天国地獄国 | artist: Aiobahn +81 | dur: 228s | yr: 2025 | tag: none",
                "天国 | artist: Mrs. GREEN APPLE | dur: 245s | yr: 2025 | tag: none",
            ),
            (
                "TRAP_MINEDIT_1",
                "桜風花 | artist: Artist A | dur: 240s | yr: 2020 | tag: none",
                "風花 | artist: Artist B | dur: 235s | yr: 2018 | tag: none",
            ),
            (
                "TRAP_MINEDIT_2",
                "Snow | artist: Artist A | dur: 210s | yr: 2021 | tag: none",
                "Snow Fragment | artist: Artist B | dur: 212s | yr: 2022 | tag: none",
            ),
            (
                "TRAP_INVERT",
                "イタズラな神様 | artist: Artist A | dur: 220s | yr: 2021 | tag: none",
                "神様のいたずら | artist: Artist B | dur: 221s | yr: 2020 | tag: none",
            ),
            (
                "TRAP_HOMONYM",
                "Blue | artist: Artist A | dur: 205s | yr: 2019 | tag: none",
                "Blue | artist: Artist B | dur: 268s | yr: 2023 | tag: none",
            ),
        ];

        let stress = report["stress_test"].as_array().expect("stress_test array");
        let mut max_diff = 0.0f64;
        let t0 = std::time::Instant::now();
        for ((name, a, b), exp) in pairs.iter().zip(stress.iter()) {
            assert_eq!(exp["name"].as_str().unwrap(), *name);
            let out = ce.score_pair_sym(a, b).expect("score_pair_sym");
            let exp_p: Vec<f64> = exp["p"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let exp_d: Vec<f64> = exp["dir"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            for i in 0..4 {
                max_diff = max_diff.max((out[i] - exp_p[i]).abs());
            }
            for i in 0..3 {
                max_diff = max_diff.max((out[4 + i] - exp_d[i]).abs());
            }
            eprintln!(
                "{name:16} rust_p=[{:.4},{:.4},{:.4},{:.4}] py_p=[{:.4},{:.4},{:.4},{:.4}]",
                out[0], out[1], out[2], out[3], exp_p[0], exp_p[1], exp_p[2], exp_p[3]
            );
        }
        eprintln!(
            "11 pairs in {:?} ({:.1} ms/pair), max_diff = {:.2e}",
            t0.elapsed(),
            t0.elapsed().as_secs_f64() * 1000.0 / pairs.len() as f64,
            max_diff
        );
        assert!(
            max_diff < 5e-3,
            "Rust vs PyTorch cross-encoder max prob diff {max_diff:.6} >= 5e-3"
        );
    }
}
