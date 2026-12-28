//! Inferência do ChibiLM em Rust puro (sem dependências de autograd).
//! Carrega model.safetensors + config.json e roda forward incremental com KV cache.

use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Deserialize, Clone, Debug)]
pub struct Config {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    #[serde(default = "default_true")]
    pub tie_embeddings: bool,
    #[serde(default)]
    pub sliding_window: Option<usize>,
}

fn default_true() -> bool { true }

struct Layer {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    mlp_norm: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

pub struct Model {
    pub cfg: Config,
    tok_emb: Vec<f32>,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    lm_head: Option<Vec<f32>>,
    pos: usize,
    head_dim: usize,
    rep: usize,
}

fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    let n_in = x.len();
    debug_assert_eq!(w.len(), out.len() * n_in);
    for (j, o) in out.iter_mut().enumerate() {
        let row = &w[j * n_in..(j + 1) * n_in];
        let mut s = 0.0f32;
        for i in 0..n_in {
            s += row[i] * x[i];
        }
        *o = s;
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x { ss += v * v; }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * scale * w[i];
    }
}

fn rope(v: &mut [f32], pos: usize, n_heads: usize, head_dim: usize, theta: f32) {
    let half = head_dim / 2;
    let freq_scale = theta.powf(-2.0 / head_dim as f32);
    // inv_freq[i] = theta^(-2i/head_dim) = freq_scale^i
    for h in 0..n_heads {
        let base = h * head_dim;
        let mut inv = 1.0f32;
        for i in 0..half {
            let ang = pos as f32 * inv;
            let (s, c) = ang.sin_cos();
            let x1 = v[base + 2 * i];
            let x2 = v[base + 2 * i + 1];
            v[base + 2 * i] = x1 * c - x2 * s;
            v[base + 2 * i + 1] = x1 * s + x2 * c;
            inv *= freq_scale;
        }
    }
}

impl Model {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let cfg: Config = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?,
        ).map_err(|e| format!("config.json inválido: {e}"))?;
        let raw = std::fs::read(dir.join("model.safetensors")).map_err(|e| format!("model.safetensors: {e}"))?;
        let st = safetensors::SafeTensors::deserialize(&raw).map_err(|e| format!("safetensors: {e}"))?;
        let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, view) in st.tensors() {
            if view.dtype() != safetensors::Dtype::F32 {
                return Err(format!("tensor {name} não é F32: {:?}", view.dtype()));
            }
            let bytes = view.data();
            let mut v = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                v.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            tensors.insert(name, v);
        }
        let mut take = |name: &str| -> Result<Vec<f32>, String> {
            tensors.remove(name).ok_or_else(|| format!("tensor ausente: {name}"))
        };
        let tok_emb = take("tok_emb.weight")?;
        let norm = take("norm.weight")?;
        let lm_head = if cfg.tie_embeddings { None } else { Some(take("lm_head.weight")?) };
        let head_dim = cfg.dim / cfg.n_heads;
        let rep = cfg.n_heads / cfg.n_kv_heads;
        let cache_len = cfg.max_seq_len * cfg.n_kv_heads * head_dim;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blocks.{i}.");
            let layer = Layer {
                attn_norm: take(&format!("{p}attn_norm.weight"))?,
                wq: take(&format!("{p}attn.wq.weight"))?,
                wk: take(&format!("{p}attn.wk.weight"))?,
                wv: take(&format!("{p}attn.wv.weight"))?,
                wo: take(&format!("{p}attn.wo.weight"))?,
                mlp_norm: take(&format!("{p}mlp_norm.weight"))?,
                gate: take(&format!("{p}mlp.gate.weight"))?,
                up: take(&format!("{p}mlp.up.weight"))?,
                down: take(&format!("{p}mlp.down.weight"))?,
                k_cache: vec![0.0; cache_len],
                v_cache: vec![0.0; cache_len],
            };
            layers.push(layer);
        }
        Ok(Model { cfg, tok_emb, layers, norm, lm_head, pos: 0, head_dim, rep })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for l in &mut self.layers {
            l.k_cache.fill(0.0);
            l.v_cache.fill(0.0);
        }
    }

    /// Roda um token na posição atual e devolve os logits do próximo token.
    pub fn forward(&mut self, token: u32) -> Vec<f32> {
        let cfg = &self.cfg;
        let dim = cfg.dim;
        let hd = self.head_dim;
        let pos = self.pos;
        let mut x = vec![0.0f32; dim];
        x.copy_from_slice(&self.tok_emb[token as usize * dim..(token as usize + 1) * dim]);

        let mut h = vec![0.0f32; dim];
        let mut q = vec![0.0f32; cfg.n_heads * hd];
        let mut k = vec![0.0f32; cfg.n_kv_heads * hd];
        let mut v = vec![0.0f32; cfg.n_kv_heads * hd];
        let mut attn_out = vec![0.0f32; cfg.n_heads * hd];
        let mut proj = vec![0.0f32; dim];
        let mut gate = vec![0.0f32; cfg.ffn_dim];
        let mut up = vec![0.0f32; cfg.ffn_dim];
        let mut ff = vec![0.0f32; cfg.ffn_dim];

        for layer in &mut self.layers {
            rmsnorm(&x, &layer.attn_norm, cfg.norm_eps, &mut h);
            matvec(&layer.wq, &h, &mut q);
            matvec(&layer.wk, &h, &mut k);
            matvec(&layer.wv, &h, &mut v);
            rope(&mut q, pos, cfg.n_heads, hd, cfg.rope_theta);
            rope(&mut k, pos, cfg.n_kv_heads, hd, cfg.rope_theta);

            let kv_stride = cfg.n_kv_heads * hd;
            let off = pos * kv_stride;
            layer.k_cache[off..off + kv_stride].copy_from_slice(&k);
            layer.v_cache[off..off + kv_stride].copy_from_slice(&v);

            let inv_sqrt = 1.0 / (hd as f32).sqrt();
            attn_out.fill(0.0);
            for head in 0..cfg.n_heads {
                let kvh = head / self.rep;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut scores = Vec::with_capacity(pos + 1);
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let kh_off = t * kv_stride + kvh * hd;
                    let kh = &layer.k_cache[kh_off..kh_off + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd { dot += qh[d] * kh[d]; }
                    let s = dot * inv_sqrt;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut sum = 0.0f32;
                for s in &mut scores { *s = (*s - max_s).exp(); sum += *s; }
                let out_h = &mut attn_out[head * hd..(head + 1) * hd];
                for t in 0..=pos {
                    let p = scores[t] / sum;
                    let vh_off = t * kv_stride + kvh * hd;
                    let vh = &layer.v_cache[vh_off..vh_off + hd];
                    for d in 0..hd { out_h[d] += p * vh[d]; }
                }
            }
            matvec(&layer.wo, &attn_out, &mut proj);
            for i in 0..dim { x[i] += proj[i]; }

            rmsnorm(&x, &layer.mlp_norm, cfg.norm_eps, &mut h);
            matvec(&layer.gate, &h, &mut gate);
            matvec(&layer.up, &h, &mut up);
            for i in 0..cfg.ffn_dim {
                let g = gate[i];
                let silu = g / (1.0 + (-g).exp());
                ff[i] = silu * up[i];
            }
            matvec(&layer.down, &ff, &mut proj);
            for i in 0..dim { x[i] += proj[i]; }
        }
        rmsnorm(&x, &self.norm, cfg.norm_eps, &mut h);
        let vocab = cfg.vocab_size;
        let mut logits = vec![0.0f32; vocab];
        let w = self.lm_head.as_deref().unwrap_or(&self.tok_emb);
        matvec(w, &h, &mut logits);
        self.pos = pos + 1;
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_logits() {
        let dir = match std::env::var("CHIBI_TEST_DIR") {
            Ok(d) => d,
            Err(_) => return,
        };
        let ids: Vec<u32> = std::env::var("CHIBI_TEST_IDS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        let mut m = Model::load(Path::new(&dir)).unwrap();
        let mut logits = Vec::new();
        for t in ids {
            logits = m.forward(t);
        }
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        let top: Vec<(usize, f32)> = idx.iter().take(5).map(|&i| (i, logits[i])).collect();
        println!("TOP5 {top:?}");
    }
}
