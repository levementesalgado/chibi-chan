//! Runtime de inferência da chibi-chan — ABI C para chamada direta via Java FFM (Panama).
//!
//! Estado atual: protótipo de fluxo/interface. `lynnq_generate` devolve uma resposta
//! simulada em JSON (texto + estados), mantendo o mesmo contrato que a inferência real
//! (Rust, modelo pequeno) vai implementar depois.
//!
//! Contrato C:
//!   const char* lynnq_version(void);
//!   Engine*     lynnq_open(const char* model_path);
//!   void        lynnq_close(Engine*);
//!   char*       lynnq_generate(Engine*, const char* prompt, uint32_t max_tokens);
//!   void        lynnq_free_string(char*);

use std::ffi::{CStr, CString};
use std::os::raw::c_char;

pub struct Engine {
    model_path: String,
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

fn mock_reply(prompt: &str, turn: u32) -> (String, &'static str, &'static str, f32, &'static str) {
    let p = prompt.to_lowercase();
    let (organ, reply) = if p.contains("oi") || p.contains("olá") || p.contains("ola") || p.contains("eai") {
        ("conversa.social", "Oi! Eu sou a chibi-chan em modo protótipo. Ainda estou aprendendo a falar direitinho, mas já dá pra brincar de conversar comigo!")
    } else if p.contains("anime") || p.contains("manga") || p.contains("jogo") {
        ("conversa.roleplay", "Anime! Esse é um dos meus assuntos favoritos. Quando eu tiver meus dados de conversa, vou conseguir puxar assunto sobre isso de verdade.")
    } else if p.contains("triste") || p.contains("mal") || p.contains("cansad") {
        ("conversa.emocional", "Poxa... se você quiser, podemos falar com calma sobre isso. Eu ainda sou só um protótipo, mas estou aqui do seu lado.")
    } else if p.contains("curios") || p.contains("fato") || p.contains("sabia") {
        ("conversa.curiosidade", "Curiosidade! O cérebro humano adora padrões e histórias. Por enquanto eu só repito um protótipo, mas logo terei curiosidades de verdade para dividir.")
    } else {
        ("conversa.nucleo", "Entendi! Este é um protótipo de fluxo: o texto ainda é simulado, mas a interface, os estados e a ponte Java↔Rust já estão funcionando.")
    };
    let moods = ["calma", "curiosa", "animada", "pensativa"];
    let gestures = ["idle", "acenar", "inclinar_cabeca", "olhar_usuario"];
    let h = hash_str(prompt).wrapping_add(turn * 2654435761);
    let mood = moods[(h as usize) % moods.len()];
    let gesture = gestures[((h >> 8) as usize) % gestures.len()];
    let energy = ((h >> 16) % 1000) as f32 / 1000.0;
    (reply.to_string(), organ, mood, energy, gesture)
}

#[no_mangle]
pub extern "C" fn lynnq_version() -> *const c_char {
    b"0.1.0-ffi-mock\0".as_ptr() as *const c_char
}

/// Abre um modelo/preset. `model_path` é apenas registrado no protótipo (pode ser "",
/// um checkpoint ou um diretório). Retorna NULL em ponteiro nulo.
#[no_mangle]
pub unsafe extern "C" fn lynnq_open(model_path: *const c_char) -> *mut Engine {
    if model_path.is_null() {
        return std::ptr::null_mut();
    }
    let path = CStr::from_ptr(model_path).to_string_lossy().into_owned();
    let engine = Engine { model_path: path, turn: 0 };
    Box::into_raw(Box::new(engine))
}

#[no_mangle]
pub unsafe extern "C" fn lynnq_close(engine: *mut Engine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Gera uma resposta. Devolve uma string JSON alocada com `CString::into_raw`;
/// o chamador deve liberar com `lynnq_free_string`.
#[no_mangle]
pub unsafe extern "C" fn lynnq_generate(
    engine: *mut Engine,
    prompt: *const c_char,
    _max_tokens: u32,
) -> *mut c_char {
    if engine.is_null() || prompt.is_null() {
        return std::ptr::null_mut();
    }
    let engine = &mut *engine;
    let prompt = CStr::from_ptr(prompt).to_string_lossy().into_owned();
    engine.turn = engine.turn.wrapping_add(1);
    let (reply, organ, mood, energy, gesture) = mock_reply(&prompt, engine.turn);
    let json = format!(
        "{{\"reply\":\"{}\",\"organ\":\"{}\",\"model\":\"{}\",\"estado\":{{\"sentimento\":\"{}\",\"movimento\":\"{}\",\"entropia\":{:.2}}}}}",
        json_escape(&reply),
        organ,
        json_escape(&engine.model_path),
        mood,
        gesture,
        energy,
    );
    CString::new(json).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn lynnq_free_string(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}
