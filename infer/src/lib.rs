//! Runtime de inferência da chibi-chan — ABI C para chamada direta via Java FFM (Panama).
//!
//! Contrato C:
//!   const char* lynnq_version(void);
//!   Engine*     lynnq_open(const char* model_path);
//!   void        lynnq_close(Engine*);
//!   char*       lynnq_generate(Engine*, const char* prompt, uint32_t max_tokens);
//!   void        lynnq_free_string(char*);
//!
//! `model_path` aponta para um diretório com `model.safetensors`, `config.json` e
//! `tokenizer.json` (gerado por `train/scripts/export_model.py`). Se vazio ou inválido,
//! cai no mock de fluxo (necessário só para testar a UI sem pesos).

mod model;

use model::Model;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use tokenizers::Tokenizer;

pub struct Engine {
    model_path: String,
    model: Option<Model>,
    tokenizer: Option<Tokenizer>,
    load_error: Option<String>,
    rng: u64,
    turn: u32,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn hash_str(s: &str) -> u32 {
    let mut h: u32 = 2166136261;
    for b in s.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

fn pb_organ(prompt: &str) -> &'static str {
    let p = prompt.to_lowercase();
    if p.contains("oi") || p.contains("olá") || p.contains("ola") || p.contains("eai") {
        "conversa.social"
    } else if p.contains("anime") || p.contains("manga") || p.contains("jogo") {
        "conversa.roleplay"
    } else if p.contains("triste") || p.contains("mal") || p.contains("cansad") {
        "conversa.emocional"
    } else if p.contains("curios") || p.contains("fato") || p.contains("sabia") {
        "conversa.curiosidade"
    } else {
        "conversa.nucleo"
    }
}

fn mock_reply(prompt: &str) -> &'static str {
    match pb_organ(prompt) {
        "conversa.social" => "Oi! Eu sou a chibi-chan em modo protótipo. Ainda estou aprendendo a falar direitinho, mas já dá pra brincar de conversar comigo!",
        "conversa.roleplay" => "Anime! Esse é um dos meus assuntos favoritos. Quando eu tiver meus dados de conversa, vou conseguir puxar assunto sobre isso de verdade.",
        "conversa.emocional" => "Poxa... se você quiser, podemos falar com calma sobre isso. Eu ainda sou só um protótipo, mas estou aqui do seu lado.",
        "conversa.curiosidade" => "Curiosidade! O cérebro humano adora padrões e histórias. Por enquanto eu só repito um protótipo, mas logo terei curiosidades de verdade para dividir.",
        _ => "Entendi! Este é um protótipo de fluxo: o texto ainda é simulado, mas a interface, os estados e a ponte Java↔Rust já estão funcionando.",
    }
}

impl Engine {
    fn sample(logits: &[f32], temperature: f32, top_k: usize, rng: &mut u64) -> u32 {
        let temp = temperature.max(1e-6);
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        idx.sort_unstable_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap());
        let k = top_k.min(idx.len());
        idx.truncate(k);
        let scaled: Vec<f32> = idx.iter().map(|&i| logits[i as usize] / temp).collect();
        let max_s = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scaled.iter().map(|s| (s - max_s).exp()).collect();
        let sum: f32 = exps.iter().sum();
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let r = (*rng % 1_000_000) as f32 / 1_000_000.0;
        let mut acc = 0.0f32;
        for (j, &e) in exps.iter().enumerate() {
            acc += e / sum;
            if r < acc { return idx[j]; }
        }
        *idx.last().unwrap()
    }

    fn generate_real(&mut self, prompt: &str, state: &str, max_tokens: u32, temperature: f32, top_k: usize) -> String {
        const PERSONA: &str = "chibi-chan é uma garota anime fofa e genki, fala com jeitinho moe, adora anime, mangá, jogos e doces, trata o usuário com carinho e gosta de dizer moe moe kyun";
        let Engine { model, tokenizer, rng, .. } = self;
        let (Some(model), Some(tok)) = (model.as_mut(), tokenizer.as_ref()) else {
            return String::new();
        };
        let templated = format!(
            "<|persona|> {PERSONA} <|estado|> {state} <|turno_usuario|> {prompt} <|turno_assistente|> "
        );
        let enc = match tok.encode(templated.as_str(), false) {
            Ok(e) => e,
            Err(e) => return format!("[erro tokenizando: {e}]"),
        };
        let bos = tok.token_to_id("<bos>").unwrap_or(1);
        let eos = tok.token_to_id("<eos>").unwrap_or(2);
        let max_seq = model.cfg.max_seq_len;
        let mut ids: Vec<u32> = Vec::with_capacity(enc.get_ids().len() + 1);
        ids.push(bos);
        ids.extend_from_slice(enc.get_ids());
        if ids.len() > max_seq { ids.truncate(max_seq); }
        model.reset();
        let mut logits = Vec::new();
        for &t in &ids {
            logits = model.forward(t);
        }
        let mut generated: Vec<u32> = Vec::new();
        let budget = (max_tokens as usize).min(max_seq.saturating_sub(ids.len()));
        for step in 0..budget {
            let next = Self::sample(&logits, temperature, top_k, rng);
            // para em eos/pad ou em qualquer token especial (ex.: próximo turno)
            if next == eos || next < 10 { break; }
            generated.push(next);
            if step + 1 < budget {
                logits = model.forward(next);
            }
        }
        if generated.is_empty() {
            return "(sem resposta)".to_string();
        }
        let text = tok.decode(&generated, true).unwrap_or_default();
        let text = text.trim().to_string();
        if text.is_empty() { "(sem resposta)".to_string() } else { text }
    }
}

#[no_mangle]
pub extern "C" fn lynnq_version() -> *const c_char {
    b"0.2.0-ffi-infer\0".as_ptr() as *const c_char
}

#[no_mangle]
pub unsafe extern "C" fn lynnq_open(model_path: *const c_char) -> *mut Engine {
    if model_path.is_null() {
        return std::ptr::null_mut();
    }
    let path = CStr::from_ptr(model_path).to_string_lossy().into_owned();
    let mut engine = Engine {
        model_path: path.clone(),
        model: None,
        tokenizer: None,
        load_error: None,
        rng: 0x9E3779B97F4A7C15,
        turn: 0,
    };
    if !path.is_empty() {
        let dir = Path::new(&path);
        let cfg = Model::load(dir);
        let tok = Tokenizer::from_file(dir.join("tokenizer.json"));
        match (cfg, tok) {
            (Ok(m), Ok(t)) => {
                engine.model = Some(m);
                engine.tokenizer = Some(t);
            }
            (Err(e), _) => engine.load_error = Some(format!("modelo: {e}")),
            (_, Err(e)) => engine.load_error = Some(format!("tokenizer: {e}")),
        }
    }
    Box::into_raw(Box::new(engine))
}

#[no_mangle]
pub unsafe extern "C" fn lynnq_close(engine: *mut Engine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lynnq_generate(
    engine: *mut Engine,
    prompt: *const c_char,
    max_tokens: u32,
) -> *mut c_char {
    if engine.is_null() || prompt.is_null() {
        return std::ptr::null_mut();
    }
    let engine = &mut *engine;
    let prompt = CStr::from_ptr(prompt).to_string_lossy().into_owned();
    engine.turn = engine.turn.wrapping_add(1);
    let h = hash_str(&prompt).wrapping_add(engine.turn.wrapping_mul(2654435761));
    engine.rng ^= (h as u64) << 32 | h as u64 | 1;

    let moods = ["feliz", "animada", "calma", "curiosa", "envergonhada", "pensativa", "empolgada", "carinhosa"];
    let gestures = ["idle", "acenar", "inclinar_cabeca", "olhar_usuario"];
    let mood = moods[(h as usize) % moods.len()];
    let reply = if let Some(err) = &engine.load_error {
        format!("[erro carregando modelo: {err}]")
    } else if engine.model.is_some() {
        engine.generate_real(&prompt, mood, max_tokens.min(96), 0.7, 40)
    } else {
        mock_reply(&prompt).to_string()
    };
    let organ = if engine.load_error.is_some() { "sistema" } else { pb_organ(&prompt) };
    let gesture = gestures[((h >> 8) as usize) % gestures.len()];
    let energy = ((h >> 16) % 1000) as f32 / 1000.0;
    let backend = if engine.model.is_some() { "real" } else { "mock" };
    let json = format!(
        "{{\"reply\":\"{}\",\"organ\":\"{}\",\"model\":\"{}\",\"backend\":\"{}\",\"estado\":{{\"sentimento\":\"{}\",\"movimento\":\"{}\",\"entropia\":{:.2}}}}}",
        json_escape(&reply),
        organ,
        json_escape(&engine.model_path),
        backend,
        mood,
        gesture,
        energy,
    );
    CString::new(json.replace('\0', "")).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn lynnq_free_string(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}
