//! tuetoken — a Rust/PyO3 port of tuetoken's BPE engine, implementing the
//! same algorithm (state-machine pre-tokenization + open-addressing hash-map
//! BPE) for a head-to-head comparison with the C version. Batch encoding uses
//! rayon work-stealing (Rust's genuine edge over the C even-shard pthreads).
//!
//! Coverage: ByteLevel BPE (fast hand-written machines + a fancy-regex Split
//! fallback for unrecognized patterns/multi-Split) AND byte_fallback/metaspace
//! SentencePiece models (char-lookup encode + NFC normalize + metaspace). The
//! only pre-tokenizer still declined is the Punctuation pre-tokenizer.

mod blockscan;
mod bpe;
mod chunk_table;
mod cut;
mod ordered;
mod raw_obj;
mod spare;
mod team;
mod cjk;
mod fast_load;
mod norm;
mod pretok;
mod pretok_pipe;
mod unicode;
mod unicode_tables;
mod utf8_simd;
#[cfg(target_arch = "x86_64")]
mod engine;
#[cfg(target_arch = "x86_64")]
mod wide;

use utf8_simd::{latin1_to_utf8_append, ucs2_to_utf8_append, ucs2_to_utf8_ptr, ucs4_to_utf8_append, ucs4_to_utf8_ptr, units_to_utf8, utf8_len};
#[cfg(target_arch = "x86_64")]
use utf8_simd::has_avx2_bmi1;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use pretok::Pretok;

/// Shortest text for the vector pipeline (`engine.rs`).
#[cfg(target_arch = "x86_64")]
const WIDE_MIN_BYTES: usize = 1;
#[cfg(target_arch = "x86_64")]
const X86_PF_DIST: usize = 24;
#[cfg(not(target_arch = "x86_64"))]
const X86_PF_DIST: usize = 0;

/// Fork safety: rayon pools (global or cached) are threads of the process that
/// created them; after `fork()` the child inherits the pool's state but not its
/// threads, so submitting work there deadlocks. We remember the pid of the
/// first process to go parallel and run everything serially in any other
/// process (e.g. a multiprocessing child that forked after the parent encoded).
fn parallel_ok() -> bool {
    static PID: OnceLock<u32> = OnceLock::new();
    *PID.get_or_init(std::process::id) == std::process::id()
}

/// Cached rayon thread pools keyed by thread count. Building a pool spawns OS
/// threads, so creating one per `encode_ordinary_batch` call made 2-thread runs
/// SLOWER than serial on short docs. We build each pool once and reuse it.
/// Returns None if the OS can't spawn the threads (caller falls back to serial).
fn fixed_pool(n: usize) -> Option<Arc<rayon::ThreadPool>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Option<Arc<rayon::ThreadPool>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    // Recover from a poisoned lock instead of aborting the interpreter.
    let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(n)
        .or_insert_with(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .ok()
                .map(Arc::new)
        })
        .clone()
}

/// Flat `[u16; 324]` ByteLevel Unicode-codepoint -> raw byte table (`u16::MAX`
/// = not in the GPT-2 byte-level alphabet). Replaces `HashMap<char, u8>` SipHash
/// during load-time vocab decoding (1 array load per char vs SipHash).
fn bytes_to_unicode_table() -> [u16; 324] {
    let mut bs = [0u32; 256];
    let mut len = 0usize;
    for (lo, hi) in [(0x21u32, 0x7e), (0xa1, 0xac), (0xae, 0xff)] {
        for b in lo..=hi {
            bs[len] = b;
            len += 1;
        }
    }
    let mut cs = bs;
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs[..len].contains(&b) {
            bs[len] = b;
            cs[len] = 256 + n;
            len += 1;
            n += 1;
        }
    }
    let mut c2b = [u16::MAX; 324];
    for i in 0..256 {
        c2b[cs[i] as usize] = bs[i] as u16;
    }
    c2b
}

/// Untrack a fresh list that holds only ints from the cyclic GC. Ints can't
/// form reference cycles, so the collector never needs to walk such a list;
/// left tracked, every collection while it is young walks every element
/// twice, which for a big `encode_*_batch` result costs more than encoding it.
/// (Like CPython's own untracking of atomic-only tuples and dicts; a list
/// later made part of a cycle by the caller would not be collected.)
/// Caller holds the GIL; `list` is not yet visible to Python code.
#[inline(always)]
unsafe fn untrack_int_list(list: *mut pyo3::ffi::PyObject) {
    #[cfg(not(any(PyPy, GraalPy)))]
    pyo3::ffi::PyObject_GC_UnTrack(list as *mut std::ffi::c_void);
    #[cfg(any(PyPy, GraalPy))]
    let _ = list;
}

/// `(chars, largest byte)` of UTF-8 `b` (chars = non-continuation bytes).
fn utf8_stats(b: &[u8]) -> (usize, u8) {
    let (mut chars, mut mx) = (0usize, 0u8);
    for c in b.chunks(255 * 32) {
        let (mut cnt, mut m) = ([0u8; 32], [0u8; 32]);
        let mut it = c.chunks_exact(32);
        for blk in &mut it {
            for j in 0..32 {
                cnt[j] += ((blk[j] as i8) >= -64) as u8;
                m[j] = m[j].max(blk[j]);
            }
        }
        for &x in it.remainder() {
            chars += ((x as i8) >= -64) as usize;
            mx = mx.max(x);
        }
        chars += cnt.iter().map(|&x| x as usize).sum::<usize>();
        mx = mx.max(m.iter().copied().max().unwrap_or(0));
    }
    (chars, mx)
}

/// For valid UTF-8 `b`: `(chars, maxchar)` to build its `str` with
/// `PyUnicode_New` (`maxchar` 127 / 255 / 0xFFFF / 0x10FFFF picks the
/// canonical kind: the largest byte gives the largest code point's range).
/// None for invalid UTF-8, and for one Latin-1 char, which CPython's decoder
/// returns as its shared single-character string.
fn utf8_plan(b: &[u8]) -> Option<(usize, u32)> {
    simdutf8::basic::from_utf8(b).ok()?;
    let (chars, mx) = utf8_stats(b);
    let maxchar = if mx < 0x80 { 127 } else if mx < 0xC4 { 255 } else if mx < 0xF0 { 0xFFFF } else { 0x10FFFF };
    if chars == 1 && maxchar == 255 {
        return None;
    }
    Some((chars, maxchar))
}

/// Valid UTF-8 with every code point `< 0x100` -> Latin-1 at `dst`.
#[inline]
unsafe fn utf8_to_ucs1(src: &[u8], dst: *mut u8) -> usize {
    utf8_simd::utf8_to_latin1(src, dst)
}

/// Valid UTF-8 with every code point `< 0x10000` -> UCS2 at `dst`.
#[inline]
unsafe fn utf8_to_ucs2(src: &[u8], dst: *mut u16) -> usize {
    utf8_simd::utf8_to_ucs2(src, dst)
}

/// Valid UTF-8 -> UCS4 at `dst`.
unsafe fn utf8_to_ucs4(src: &[u8], dst: *mut u32) {
    let (n, p) = (src.len(), src.as_ptr());
    let (mut i, mut o) = (0usize, 0usize);
    while i < n {
        let b = *p.add(i) as u32;
        let c1 = || (*p.add(i + 1) as u32) & 0x3F;
        let (c, l) = if b < 0x80 {
            (b, 1)
        } else if b < 0xE0 {
            (((b & 0x1F) << 6) | c1(), 2)
        } else if b < 0xF0 {
            (((b & 0x0F) << 12) | (c1() << 6) | (*p.add(i + 2) as u32 & 0x3F), 3)
        } else {
            (((b & 0x07) << 18) | (c1() << 12) | ((*p.add(i + 2) as u32 & 0x3F) << 6) | (*p.add(i + 3) as u32 & 0x3F), 4)
        };
        *dst.add(o) = c;
        i += l;
        o += 1;
    }
}

/// Write valid UTF-8 `src` into the data `dst` of a fresh `str` made by
/// `PyUnicode_New(chars, maxchar)` from `utf8_plan(src)`. Touches no
/// Python state, so it may run on any thread.
unsafe fn utf8_fill_raw(dst: *mut u8, src: &[u8], maxchar: u32) {
    match maxchar {
        127 => std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()),
        255 => {
            utf8_to_ucs1(src, dst);
        }
        0xFFFF => {
            utf8_to_ucs2(src, dst as *mut u16);
        }
        _ => utf8_to_ucs4(src, dst as *mut u32),
    }
}

/// Copy `n` bytes in 16-byte blocks: reads and writes up to 15 bytes past
/// `src + n` / `dst + n`, so both must have that room.
#[inline(always)]
unsafe fn copy16_over(src: *const u8, dst: *mut u8, n: usize) {
    let mut i = 0usize;
    while i < n {
        std::ptr::copy_nonoverlapping(src.add(i), dst.add(i), 16);
        i += 16;
    }
}

/// Write UCS2 `units` into the data `dst` of a fresh `str` of `kind` (2:
/// as is; 0 / 1: every unit is `< 0x100`).
unsafe fn units_fill_raw(dst: *mut u8, units: &[u16], kind: u8) {
    if kind == 2 {
        std::ptr::copy_nonoverlapping(units.as_ptr() as *const u8, dst, units.len() * 2);
    } else {
        for (i, &u) in units.iter().enumerate() {
            *dst.add(i) = u as u8;
        }
    }
}

/// Build a Python str from decoded bytes. Valid UTF-8 (the usual case) is
/// transcoded straight into a `str` of the right kind; invalid bytes go
/// through CPython's decoder (U+FFFD replacement, exactly CPython's rules).
#[inline]
fn bytes_to_pystr<'py>(py: Python<'py>, buf: &[u8]) -> Bound<'py, PyString> {
    valid_to_pystr(py, buf).unwrap_or_else(|| replaced_to_pystr(py, buf))
}

/// The usual case of `bytes_to_pystr`; `None` for bytes that CPython's decoder
/// has to look at (invalid UTF-8, or see `utf8_plan`).
#[inline]
fn valid_to_pystr<'py>(py: Python<'py>, buf: &[u8]) -> Option<Bound<'py, PyString>> {
    if buf.is_empty() {
        return Some(PyString::new(py, ""));
    }
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
    if let Some((chars, maxchar)) = utf8_plan(buf) {
        unsafe {
            let obj = pyo3::ffi::PyUnicode_New(chars as pyo3::ffi::Py_ssize_t, maxchar);
            if !obj.is_null() {
                utf8_fill_raw(pyo3::ffi::PyUnicode_DATA(obj) as *mut u8, buf, maxchar);
                return Some(Bound::from_owned_ptr(py, obj).cast_into_unchecked());
            }
            pyo3::ffi::PyErr_Clear();
        }
    }
    None
}

/// The other case of `bytes_to_pystr`.
fn replaced_to_pystr<'py>(py: Python<'py>, buf: &[u8]) -> Bound<'py, PyString> {
    unsafe {
        let obj = pyo3::ffi::PyUnicode_DecodeUTF8(
            buf.as_ptr() as *const std::os::raw::c_char,
            buf.len() as pyo3::ffi::Py_ssize_t,
            c"replace".as_ptr(),
        );
        if !obj.is_null() {
            return Bound::from_owned_ptr(py, obj).cast_into_unchecked();
        }
        pyo3::ffi::PyErr_Clear();
    }
    match std::str::from_utf8(buf) {
        Ok(s) => PyString::new(py, s),
        Err(_) => PyString::new(py, &String::from_utf8_lossy(buf)),
    }
}

/// Where an unfinished character at the end of `text` begins. A timestamp of
/// Whisper that is left out ends it: `transformers` decodes both sides on their
/// own, so it becomes U+FFFD even if the rest of it follows.
#[inline]
fn unfinished_char(text: &[u8]) -> Option<usize> {
    if *text.last()? < 0x80 {
        return None;
    }
    let from = text.len().saturating_sub(3);
    let at = from + text[from..].iter().rposition(|&b| b >= 0xC0)?;
    matches!(std::str::from_utf8(&text[at..]), Err(e) if e.error_len().is_none()).then_some(at)
}

/// Build a Python ASCII `str` directly into `PyUnicode_New(len, 127)` when the
/// caller has already proven every byte is `< 0x80` (zero UTF-8 scan).
#[inline]
fn ascii_bytes_to_pystr<'py>(py: Python<'py>, buf: &[u8]) -> Bound<'py, PyString> {
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
    unsafe {
        let obj = pyo3::ffi::PyUnicode_New(buf.len() as pyo3::ffi::Py_ssize_t, 127);
        if !obj.is_null() {
            if !buf.is_empty() {
                let dst = pyo3::ffi::PyUnicode_1BYTE_DATA(obj);
                std::ptr::copy_nonoverlapping(buf.as_ptr(), dst, buf.len());
            }
            return Bound::from_owned_ptr(py, obj).cast_into_unchecked();
        }
        pyo3::ffi::PyErr_Clear();
    }
    bytes_to_pystr(py, buf)
}

/// Compact 16-byte cache-aligned decode table entry: tokens `<= 12` bytes
/// (~98.5% of real LLM tokens) live completely inline with zero `byte_arena`
/// indirection and copy in a single 16-byte SIMD unaligned store.
const DEC_FLAG_NON_ASCII: u8 = 1;
const DEC_FLAG_SPECIAL: u8 = 2;
const DEC_OUTLINE_LEN: u8 = 255;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct DecodeEntry {
    /// Inline token bytes (`0..=12`) when `len != DEC_OUTLINE_LEN`;
    /// otherwise `[off_u32_ne (0..4), len_u32_ne (4..8)]` into `byte_arena`.
    data: [u8; 12],
    len: u8,
    flags: u8,
    /// for building `str`s in the same pass: chars that start in the token
    /// (saturating at 255), `str` kind, `DW_FAST` (see `wide_meta`)
    wm: u16,
}
/// `DecodeEntry::wm`: a complete token of at most 255 chars
const DW_FAST: u16 = 1 << 10;
/// `DecodeEntry::wm`: as many ones from this bit on as the `str` kind says, so
/// that the OR of a row's tokens has as many as its largest kind
const DW_KIND_SHIFT: u32 = 11;
/// `DecodeEntry::tail`: `DW_FAST`, and the bit of `len` that only
/// `DEC_OUTLINE_LEN` has
const TAIL_WHOLE: u32 = (DW_FAST as u32) << 16;
const TAIL_LONG: u32 = 0x80;
/// The decode loops fetch table entries this many tokens ahead.
const DEC_AHEAD: usize = 32;

/// One token's decoded text as UCS2 code units, for building `str`s of kind
/// 2 (any BMP text past Latin-1: Cyrillic, Arabic, CJK, ...) directly.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Ucs2Entry {
    /// `count <= 7` units inline; else `[off_lo, off_hi]` into
    /// `WideDecode::arena2`
    u: [u16; 7],
    /// unit count (`U2_COUNT`), `str` kind, `U2_FAST`, `U2_SPECIAL`
    n: u16,
}
const U2_COUNT: u16 = 0xFFF;
/// a complete token of kind <= 2 and at most 4095 chars; others are decoded
/// from their bytes (or send the row to the byte path)
const U2_FAST: u16 = 1 << 14;
const U2_SPECIAL: u16 = 1 << 15;

/// `WideDecode::meta` bits: chars that start in the token (its bytes that
/// are not UTF-8 continuation bytes), the `str` kind those chars need (0
/// ascii, 1 latin-1, 2 ucs2, 3 ucs4: from the largest such byte), the bytes
/// are complete UTF-8 on their own, special, and "can never be part of valid
/// UTF-8" (then `WideDecode::piece` is unused).
const WM_CHARS: u32 = 0xFF_FFFF;
const WM_KIND_SHIFT: u32 = 24;
const WM_COMPLETE: u32 = 1 << 26;
const WM_SPECIAL: u32 = 1 << 27;
const WM_INVALID: u32 = 1 << 28;

/// `WideDecode::piece` of a token that is not complete UTF-8, as a step of
/// the UTF-8 automaton over a row's tokens (state: continuation bytes still
/// needed, and which ranges the next byte may be in):
/// bits 0-1 `k_in`, its leading continuation bytes; bit 2, it is nothing
/// else; bits 3-4 continuation bytes its last char still needs; bits 5-6 its
/// first byte's range (0x80/0x90/0xA0/0xB0 + 0..15); bits 7-10 the ranges
/// allowed for the next byte (after a lone E0 / ED / F0 / F4 lead).
const WP_ALL_CONT: u16 = 1 << 2;

/// Decode `bytes`, part of valid UTF-8, into chars at `put`, carrying a char
/// split across calls in `cp` / `need` (start both at 0).
#[inline(always)]
fn utf8_carry(bytes: &[u8], cp: &mut u32, need: &mut u32, mut put: impl FnMut(u32)) {
    for &b in bytes {
        let b = b as u32;
        if b & 0xC0 == 0x80 {
            *cp = (*cp << 6) | (b & 0x3F);
            *need -= 1;
            if *need == 0 {
                put(*cp);
            }
        } else if b < 0x80 {
            put(b);
        } else if b < 0xE0 {
            (*cp, *need) = (b & 0x1F, 1);
        } else if b < 0xF0 {
            (*cp, *need) = (b & 0x0F, 2);
        } else {
            (*cp, *need) = (b & 0x07, 3);
        }
    }
}

/// `(WideDecode::meta without WM_SPECIAL, WideDecode::piece)` of token bytes `b`.
fn wide_meta(b: &[u8]) -> (u32, u16) {
    let (mut starts, mut lead) = (0u32, 0u8);
    for &c in b.iter().filter(|&&c| c & 0xC0 != 0x80) {
        starts += 1;
        lead = lead.max(c);
    }
    let kind = if lead < 0x80 { 0 } else if lead < 0xC4 { 1 } else if lead < 0xF0 { 2 } else { 3 };
    let m = starts.min(WM_CHARS) | (kind << WM_KIND_SHIFT);
    if starts > WM_CHARS {
        (m | WM_INVALID, 0)
    } else if std::str::from_utf8(b).is_ok() {
        (m | WM_COMPLETE, 0)
    } else {
        match utf8_piece(b) {
            Some(p) => (m, p),
            None => (m | WM_INVALID, 0),
        }
    }
}

/// `wide_meta` of the `len` bytes at `arena[off]`. Most tokens are short and
/// complete UTF-8: these take no branch per byte.
#[inline]
fn wide_meta_at(arena: &[u8], off: usize, len: usize) -> (u32, u16) {
    const HIGH: u128 = u128::from_ne_bytes([0x80; 16]);
    if let (true, Some(b)) = (len <= 12, arena.get(off..off + 16)) {
        let x = u128::from_le_bytes(b.try_into().unwrap()) & ((1u128 << (8 * len)) - 1);
        // each byte's class in its bit 7; a shift by `k` tests bit `7 - k`
        let high = x & HIGH;
        if high == 0 {
            return (len as u32 | WM_COMPLETE, 0);
        }
        let (cont, lead) = (high & !(x << 1), high & (x << 1));
        let three = lead & (x << 2);
        let is = |c: u8| {
            let y = x ^ u128::from_ne_bytes([c; 16]);
            !(((y & !HIGH) + !HIGH) | y | !HIGH)
        };
        // 4-byte characters, overlong ones and surrogates: the general way
        let other = (three & (x << 3)) | is(0xC0) | is(0xC1) | ((is(0xE0) << 8) & !(x << 2)) | ((is(0xED) << 8) & (x << 2));
        if other == 0 && cont == (lead << 8) | (three << 16) {
            let past_latin1 = lead & ((x << 2) | (x << 3) | (x << 4) | (x << 5)) != 0;
            return ((len as u32 - cont.count_ones()) | ((1 + past_latin1 as u32) << WM_KIND_SHIFT) | WM_COMPLETE, 0);
        }
    }
    wide_meta(&arena[off..off + len])
}

/// The `WideDecode::piece` of `b`, a token that is not complete UTF-8; None
/// if no context makes it valid (stray or excess continuation bytes, bad
/// leads, overlongs, surrogates, > U+10FFFF).
fn utf8_piece(b: &[u8]) -> Option<u16> {
    let n = b.len();
    let k_in = b.iter().take_while(|&&c| c & 0xC0 == 0x80).count();
    if k_in > 3 || n == 0 {
        return None;
    }
    let fb = if k_in > 0 { ((b[0] >> 4) & 3) as u16 } else { 0 };
    if k_in == n {
        return Some(k_in as u16 | WP_ALL_CONT | fb << 5 | 0xF << 7);
    }
    let (mut j, mut c_out, mut allowed) = (k_in, 0u16, 0xFu16);
    while j < n {
        let l = b[j];
        let len = match l {
            0x00..=0x7F => 1,
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => return None,
        };
        let take = len.min(n - j);
        for q in 1..take {
            let c = b[j + q];
            let ok = c & 0xC0 == 0x80
                && (q != 1
                    || match l {
                        0xE0 => c >= 0xA0,
                        0xED => c <= 0x9F,
                        0xF0 => c >= 0x90,
                        0xF4 => c <= 0x8F,
                        _ => true,
                    });
            if !ok {
                return None;
            }
        }
        if take < len {
            c_out = (len - take) as u16;
            if take == 1 {
                allowed = match l {
                    0xE0 => 0b1100,
                    0xED => 0b0011,
                    0xF0 => 0b1110,
                    0xF4 => 0b0001,
                    _ => 0xF,
                };
            }
        }
        j += take;
    }
    Some(k_in as u16 | c_out << 3 | fb << 5 | allowed << 7)
}

/// Per-token decoded text, so a row of complete tokens becomes its `str`
/// without a UTF-8 decode: one pass sums chars and kinds, the next copies
/// each token's code units into the new string.
struct WideDecode {
    meta: Vec<u32>,
    /// see `utf8_piece` (tokens that are not complete UTF-8)
    piece: Vec<u16>,
    e2: Vec<Ucs2Entry>,
    /// outline units, padded so 16-byte block copies may read past the end
    arena2: Vec<u16>,
}

/// What the list of a document gets besides its tokens: ids before and after
/// them, at most `budget` tokens (the last ones if `trunc_left`), and a second
/// list of as many ones. With `early`, documents are read only as far as the
/// budget needs.
#[derive(Clone, Copy, Default)]
struct RowFrame<'a> {
    prefix: &'a [u32],
    suffix: &'a [u32],
    budget: Option<usize>,
    trunc_left: bool,
    mask: bool,
    early: bool,
}

/// An array that parallel tasks fill, each of them its own elements.
struct Slots<R>(*mut R);
// SAFETY: see above
unsafe impl<R: Send> Sync for Slots<R> {}
impl<R> Slots<R> {
    fn at(&self, i: usize) -> *mut R {
        self.0.wrapping_add(i)
    }
}

/// One decoded row (see `Tokenizer::raw_text`).
enum RowText {
    /// the finished `str`
    Str(usize),
    /// characters of `str` kind `kind` for a short one, at `at` (first a
    /// byte offset in the buffer of the task)
    Short { at: usize, chars: u32, kind: u8 },
    /// its bytes, for CPython's decoder (not UTF-8, or a shared object)
    Bytes(Vec<u8>),
    /// not a list of plain ints
    #[cfg_attr(not(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))), allow(dead_code))]
    Unread,
}

/// How one decoded row becomes a `str` (see `decode_batch`).
enum RowPlan {
    /// valid text of `chars` chars and `str` kind `kind`, gathered straight
    /// into its `str` once allocated (`Tokenizer::fill_row_text`)
    Planned { chars: usize, kind: u8 },
    /// gathered UTF-8; `maxchar` for `PyUnicode_New` (0 = CPython's decoder
    /// builds it: invalid UTF-8, replaced as CPython does, or see `utf8_plan`)
    Bytes { buf: Vec<u8>, chars: usize, maxchar: u32 },
}

/// Where a decode loop is: at token `i`, with `o` units written and `chars`
/// characters in them; `seen` is the OR of the tokens' flags.
struct DecodeAt {
    i: usize,
    o: usize,
    chars: usize,
    seen: u32,
}

/// Appends to `out` the bytes of tokens from `at` on, as long as they are what
/// most tokens are: complete UTF-8, in the table itself (`e.tail() & odd ==
/// TAIL_WHOLE`), and there is room for 16 bytes more, i.e. `o <= last`.
/// Apart from the loop for other tokens, so that all it needs is in registers.
///
/// # Safety
/// `at.o + 16` bytes at `out` for every `at.o <= last`.
#[inline(never)]
unsafe fn copy_whole_utf8(table: &[DecodeEntry], ids: &[u32], odd: u32, out: *mut u8, last: usize, at: &mut DecodeAt) {
    let (tp, tn, n) = (table.as_ptr(), table.len(), ids.len());
    let DecodeAt { mut i, mut o, mut chars, mut seen } = *at;
    let mut stop = n.saturating_sub(DEC_AHEAD);
    'row: loop {
        let ahead = stop != n;
        while i < stop {
            if ahead {
                chunk_table::prefetch(tp.wrapping_add(*ids.get_unchecked(i + DEC_AHEAD) as usize) as *const u8);
            }
            let t = *ids.get_unchecked(i) as usize;
            if t >= tn || o > last {
                break 'row;
            }
            let e = tp.add(t);
            let x = (*e).tail();
            if x & odd != TAIL_WHOLE {
                break 'row;
            }
            std::ptr::copy_nonoverlapping(e as *const u8, out.add(o), 16);
            o += (x & 0xFF) as usize;
            chars += (x >> 16 & 0xFF) as usize;
            seen |= x;
            i += 1;
        }
        if stop == n {
            break;
        }
        stop = n;
    }
    *at = DecodeAt { i, o, chars, seen };
}

/// `copy_whole_utf8` for tokens in UCS2 (`e.n & odd == U2_FAST`); does not
/// count characters, which are units here. With `LONG` for tokens of up to 15
/// units, else of up to 7: those are in the table itself. In text with many
/// long words it is faster to always copy 15 than to guess which need it.
///
/// # Safety
/// `at.o + 16` units at `out` for every `at.o <= last`; `odd` excludes tokens
/// that are too long.
#[inline(never)]
unsafe fn copy_whole_ucs2<const LONG: bool>(w: &WideDecode, ids: &[u32], odd: u32, out: *mut u16, last: usize, at: &mut DecodeAt) {
    let (tp, tn, n, far) = (w.e2.as_ptr(), w.e2.len(), ids.len(), w.arena2.as_ptr());
    let DecodeAt { mut i, mut o, mut seen, .. } = *at;
    let mut stop = n.saturating_sub(DEC_AHEAD);
    'row: loop {
        let ahead = stop != n;
        while i < stop {
            if ahead {
                chunk_table::prefetch(tp.wrapping_add(*ids.get_unchecked(i + DEC_AHEAD) as usize) as *const u8);
            }
            let t = *ids.get_unchecked(i) as usize;
            if t >= tn || o > last {
                break 'row;
            }
            let e = tp.add(t);
            let x = (*e).n as u32;
            if x & odd != U2_FAST as u32 {
                break 'row;
            }
            let k = (x & U2_COUNT as u32) as usize;
            let mut src = e as *const [u64; 2];
            if LONG {
                // (`far` has room for reading 16 units from everywhere)
                let at = if k > 7 { (*e).far() } else { 0 };
                let rest = (far.add(at + 8) as *const [u64; 2]).read_unaligned();
                (out.add(o + 8) as *mut [u64; 2]).write_unaligned(rest);
                src = if k > 7 { far.add(at) as *const [u64; 2] } else { src };
            }
            (out.add(o) as *mut [u64; 2]).write_unaligned(src.read_unaligned());
            o += k;
            seen |= x;
            i += 1;
        }
        if stop == n {
            break;
        }
        stop = n;
    }
    (at.i, at.o, at.seen) = (i, o, seen);
}

impl Ucs2Entry {
    /// Where a token of more than 7 units is in `WideDecode::arena2`
    #[inline(always)]
    fn far(&self) -> usize {
        self.u[0] as usize | (self.u[1] as usize) << 16
    }
}

impl DecodeEntry {
    /// `len`, `flags` and `wm` as one number
    #[inline(always)]
    fn tail(&self) -> u32 {
        self.len as u32 | (self.flags as u32) << 8 | (self.wm as u32) << 16
    }

    #[inline(always)]
    fn outline_span(&self) -> (usize, usize) {
        let off = u32::from_ne_bytes([self.data[0], self.data[1], self.data[2], self.data[3]]) as usize;
        let len = u32::from_ne_bytes([self.data[4], self.data[5], self.data[6], self.data[7]]) as usize;
        (off, len)
    }
}

/// Address of a function that CPython exports without declaring it, or 0.
#[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
fn python_symbol(name: &std::ffi::CStr) -> usize {
    #[cfg(unix)]
    {
        extern "C" {
            fn dlsym(handle: *mut std::ffi::c_void, symbol: *const std::ffi::c_char) -> *mut std::ffi::c_void;
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let rtld_default = -2isize as *mut std::ffi::c_void;
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let rtld_default = std::ptr::null_mut();
        // SAFETY: only looks the name up
        unsafe { dlsym(rtld_default, name.as_ptr()) as usize }
    }
    #[cfg(not(unix))]
    {
        let _ = name;
        0
    }
}

/// `minor` of the running Python 3.minor. From `Py_GetVersion()` ("3.12.3
/// (main, ...)"): a function, unlike the `Py_Version` data symbol, which a
/// Windows DLL import cannot link as a plain extern static.
#[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
fn python_minor() -> Option<u32> {
    // SAFETY: a static string
    let v = unsafe { std::ffi::CStr::from_ptr(pyo3::ffi::Py_GetVersion()) }.to_bytes();
    let mut it = v.split(|&c| c == b'.' || c == b' ').map(|p| std::str::from_utf8(p).ok()?.parse::<u32>().ok());
    if it.next()?? != 3 {
        return None;
    }
    it.next()?
}

/// Token-id ints that lie next to each other (CPython 3.12+, 64-bit, GIL builds).
///
/// Returning `list[int]` means one INCREF per id when the list is built and one
/// DECREF per id when it dies, each a write to a different int object: more
/// time than the tokenization itself on token-dense text. CPython treats an
/// object whose low 32 refcount bits are all ones as immortal (how it pins
/// small ints and interned strings): INCREF / DECREF then only read it.
///
/// One process-wide pool of such ints, grown under the GIL to the largest
/// vocabulary seen, is shared by every tokenizer. The int `i` is the 32 bytes at
/// `base + 32 * i`, so a list is filled with arithmetic instead of a table of
/// pointers, and `decode` gets an id from its pointer without reading the
/// object. The interpreter keeps its own ints `0..=256` in the same way; there
/// can only be one of each, so those are the ones used.
///
/// Off when the probe does not find exactly this layout;
/// `TUETOKEN_MORTAL_INTS=1` turns it off.
#[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
mod int_pool {
    use pyo3::ffi;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// An int object with one digit: refcount word, type, sign and number of
    /// digits, digit.
    type Obj = [u64; 4];
    const SIZE: usize = std::mem::size_of::<Obj>();
    /// The interpreter's own ints are `0..SMALL`.
    const SMALL: usize = 257;
    /// Most ints the pool takes. This reserves 32 MiB of addresses; memory is
    /// used up to the largest vocabulary only.
    const ROOM: usize = 1 << 20;

    #[derive(Clone, Copy)]
    pub(super) struct Pool {
        /// address of the interpreter's 0
        small: usize,
        /// where the pool's own 0 would be
        base: usize,
        len: usize,
    }

    struct Made {
        pool: Pool,
        /// what every int of the pool starts with
        head: [u64; 3],
    }
    /// `None`: not tried yet; `Some(None)`: not on this interpreter.
    static MADE: std::sync::Mutex<Option<Option<Made>>> = std::sync::Mutex::new(None);
    // the same for readers; `LEN` is written last, and 0 = no pool
    static AT_SMALL: AtomicUsize = AtomicUsize::new(0);
    static AT_BASE: AtomicUsize = AtomicUsize::new(0);
    static LEN: AtomicUsize = AtomicUsize::new(0);

    unsafe fn word(p: *mut ffi::PyObject) -> *mut u64 {
        p as *mut u64 // ob_refcnt (and on 3.14+ ob_overflow / ob_flags)
    }

    #[inline]
    unsafe fn reads_immortal(p: *mut ffi::PyObject) -> bool {
        (*word(p) as u32 as i32) < 0 // CPython's _Py_IsImmortal on 64-bit GIL builds
    }

    /// Check the layout on live objects and set up an empty pool. Only versions
    /// whose layout was tested are let in: 3.12 / 3.13, where the word of an
    /// immortal object is that of the small ints, and 3.14, where the
    /// interpreter's own `_Py_SetImmortal` writes it (there are flags in it).
    /// Linux and macOS only: Windows was not tested.
    unsafe fn probe() -> Option<Made> {
        if !cfg!(all(target_endian = "little", unix)) || std::env::var_os("TUETOKEN_MORTAL_INTS").is_some() {
            return None;
        }
        let minor = crate::python_minor()?;
        // the small ints: next to each other, in order, immortal
        let small = ffi::PyLong_FromLong(0) as usize;
        for i in 0..SMALL {
            let p = ffi::PyLong_FromLong(i as _);
            if p as usize != small + SIZE * i || !reads_immortal(p) {
                return None;
            }
        }
        // the pattern: an int made immortal (and leaked)
        const X: u32 = 987_654_321;
        let t = ffi::PyLong_FromLong(X as _);
        if t.is_null() {
            ffi::PyErr_Clear();
            return None;
        }
        match minor {
            12 | 13 if *word(small as *mut _) == 0xFFFF_FFFF => *word(t) = 0xFFFF_FFFF,
            14 => {
                let f = crate::python_symbol(c"_Py_SetImmortal");
                if f == 0 {
                    return None;
                }
                let f: unsafe extern "C" fn(*mut ffi::PyObject) = std::mem::transmute(f);
                f(t);
            }
            _ => return None,
        }
        let [w, ty, tag, _] = *(t as *const Obj);
        if ty != &raw mut ffi::PyLong_Type as u64 || tag != 8 || *(t as *const u32).add(6) != X {
            return None;
        }
        // an object of our own must be as good as the interpreter's
        let own = Box::into_raw(Box::new([w, ty, tag, X as u64 + 1])) as *mut ffi::PyObject;
        ffi::Py_IncRef(own);
        ffi::Py_IncRef(own);
        ffi::Py_DecRef(own);
        ffi::Py_DecRef(own);
        ffi::Py_DecRef(own);
        let ok = reads_immortal(own)
            && *word(own) == w
            && ffi::PyLong_AsLongLong(own) == X as i64 + 1
            && ffi::PyObject_RichCompareBool(own, t, ffi::Py_GT) == 1
            && ffi::PyErr_Occurred().is_null();
        if !ok {
            ffi::PyErr_Clear();
            return None;
        }
        let bytes = ROOM * SIZE;
        let base = std::alloc::alloc(std::alloc::Layout::from_size_align(bytes, 2 << 20).ok()?);
        if base.is_null() {
            return None;
        }
        crate::chunk_table::advise_hugepage(base, bytes);
        Some(Made { pool: Pool { small, base: base as usize, len: 0 }, head: [w, ty, tag] })
    }

    /// The pool with the ints `0..n` in it, or `None` where that does not
    /// work. The caller holds the GIL.
    pub(super) fn grow(n: usize) -> Option<Pool> {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the GIL is held
        let made = made.get_or_insert_with(|| unsafe { probe() }).as_mut()?;
        if n > ROOM {
            return None;
        }
        let Pool { small, base, len } = made.pool;
        if n > len {
            let [w, ty, tag] = made.head;
            for i in len.max(SMALL)..n {
                // SAFETY: `i < ROOM`, and nobody has a pointer to it yet
                unsafe { (base as *mut Obj).add(i).write([w, ty, tag, i as u64]) };
            }
            made.pool.len = n;
            AT_SMALL.store(small, Ordering::Relaxed);
            AT_BASE.store(base, Ordering::Relaxed);
            LEN.store(n, Ordering::Release);
        }
        Some(made.pool)
    }

    /// The pool as it is, if there is one.
    #[inline]
    pub(super) fn current() -> Option<Pool> {
        let len = LEN.load(Ordering::Acquire);
        (len != 0).then(|| Pool { small: AT_SMALL.load(Ordering::Relaxed), base: AT_BASE.load(Ordering::Relaxed), len })
    }

    impl Pool {
        #[inline]
        pub(super) fn len(self) -> usize {
            self.len
        }

        /// Write the objects of `ids` to `dst`. There is nothing to count, so
        /// this needs no GIL. False if an id is not in the pool: what was
        /// written for ids from [`Self::len`] on is no object.
        ///
        /// # Safety
        /// `dst` has room for `ids.len()` pointers.
        #[inline]
        pub(super) unsafe fn fill(self, ids: &[u32], dst: *mut *mut ffi::PyObject) -> bool {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    return self.fill_avx512(ids, dst);
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    return self.fill_avx2(ids, dst);
                }
            }
            self.fill_any(ids, dst)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f")]
        unsafe fn fill_avx512(self, ids: &[u32], dst: *mut *mut ffi::PyObject) -> bool {
            self.fill_any(ids, dst)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn fill_avx2(self, ids: &[u32], dst: *mut *mut ffi::PyObject) -> bool {
            self.fill_any(ids, dst)
        }

        #[inline(always)]
        unsafe fn fill_any(self, ids: &[u32], dst: *mut *mut ffi::PyObject) -> bool {
            // a mask rather than a choice of two fields, which the compiler
            // would load one by one
            let (base, other) = (self.base, self.small.wrapping_sub(self.base));
            let mut top = 0u32;
            for (i, &t) in ids.iter().enumerate() {
                let from = base.wrapping_add(((t < SMALL as u32) as usize).wrapping_neg() & other);
                *(dst as *mut usize).add(i) = from.wrapping_add(t as usize * SIZE);
                top = top.max(t);
            }
            (top as usize) < self.len
        }

        /// Write the object of the small int `id` `n` times to `dst`.
        ///
        /// # Safety
        /// `dst` has room for `n` pointers.
        pub(super) unsafe fn fill_same(self, id: u8, dst: *mut *mut ffi::PyObject, n: usize) {
            let p = self.small.wrapping_add(id as usize * SIZE);
            for i in 0..n {
                *(dst as *mut usize).add(i) = p;
            }
        }

        /// Ids of the first of the `n` objects at `src`, up to the first one
        /// that is not from the pool or a small int; returns how many.
        ///
        /// # Safety
        /// `n` pointers to live objects at `src`, room for `n` ids at `dst`.
        #[inline]
        pub(super) unsafe fn read(self, src: *const *mut ffi::PyObject, n: usize, dst: *mut u32) -> usize {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    return self.read_avx512(src, n, dst);
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    return self.read_avx2(src, n, dst);
                }
            }
            self.read_any(src, n, dst)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f")]
        unsafe fn read_avx512(self, src: *const *mut ffi::PyObject, n: usize, dst: *mut u32) -> usize {
            self.read_any(src, n, dst)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn read_avx2(self, src: *const *mut ffi::PyObject, n: usize, dst: *mut u32) -> usize {
            self.read_any(src, n, dst)
        }

        #[inline(always)]
        unsafe fn read_any(self, src: *const *mut ffi::PyObject, n: usize, dst: *mut u32) -> usize {
            const STEP: usize = 16;
            let src = src as *const usize;
            let (base, small, len) = (self.base, self.small, self.len * SIZE);
            let mut i = 0;
            while i + STEP <= n {
                // in arrays of its own, so that this becomes vector code
                let p = (src.add(i) as *const [usize; STEP]).read_unaligned();
                let mut ids = [0u32; STEP];
                let mut miss = 0u64;
                for k in 0..STEP {
                    let (own, other) = (p[k].wrapping_sub(base), p[k].wrapping_sub(small));
                    let at = if own < len { own } else { other };
                    ids[k] = (at / SIZE) as u32;
                    miss |= ((own >= len) & (other >= SMALL * SIZE)) as u64;
                }
                if miss != 0 {
                    break;
                }
                (dst.add(i) as *mut [u32; STEP]).write_unaligned(ids);
                i += STEP;
            }
            while i < n {
                let p = *src.add(i);
                let (own, other) = (p.wrapping_sub(base), p.wrapping_sub(small));
                if own >= len && other >= SMALL * SIZE {
                    break;
                }
                *dst.add(i) = ((if own < len { own } else { other }) / SIZE) as u32;
                i += 1;
            }
            i
        }
    }
}

#[cfg(not(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
mod int_pool {
    use pyo3::ffi::PyObject;
    /// there is none
    #[derive(Clone, Copy)]
    pub(super) enum Pool {}
    pub(super) fn grow(_: usize) -> Option<Pool> {
        None
    }
    pub(super) fn current() -> Option<Pool> {
        None
    }
    impl Pool {
        pub(super) fn len(self) -> usize {
            match self {}
        }
        pub(super) unsafe fn fill(self, _: &[u32], _: *mut *mut PyObject) -> bool {
            match self {}
        }
        pub(super) unsafe fn fill_same(self, _: u8, _: *mut *mut PyObject, _: usize) {
            match self {}
        }
        pub(super) unsafe fn read(self, _: *const *mut PyObject, _: usize, _: *mut u32) -> usize {
            match self {}
        }
    }
}

/// The int objects of the ids of a vocabulary.
struct Ints {
    pool: Option<int_pool::Pool>,
    /// one per id if there is no pool
    table: Vec<Py<PyAny>>,
}

/// Runtime-verified direct `PyLongObject` 1-digit fast reader for CPython 3.12+
/// 64-bit (handles `0 <= id < 2^30` in 3 instructions with zero C-API calls).
/// Self-verifies layout once against live `PyLong` objects so any future ABI
/// change automatically and safely disables the inline path.
#[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
#[inline]
fn pylong_inline_ok(_py: Python<'_>) -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0); // 0=unchecked, 1=no, 2=yes
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    let ok = unsafe {
        use pyo3::ffi;
        let lt = &raw mut ffi::PyLong_Type;
        let p0 = ffi::PyLong_FromLong(0);
        let p1 = ffi::PyLong_FromLong(1);
        let pbig = ffi::PyLong_FromLong(199_999);
        let pneg = ffi::PyLong_FromLong(-1);
        let p2d = ffi::PyLong_FromLongLong(1i64 << 30);
        let mut good = false;
        if !p0.is_null() && !p1.is_null() && !pbig.is_null() && !pneg.is_null() && !p2d.is_null() {
            let tag = |p: *mut ffi::PyObject| *(p as *const usize).add(2) & !4usize;
            let dig = |p: *mut ffi::PyObject| *(p as *const u32).add(6);
            good = ffi::Py_TYPE(p0) == lt
                && ffi::Py_TYPE(p1) == lt
                && ffi::Py_TYPE(pbig) == lt
                && tag(p0) == 1
                && dig(p0) == 0
                && tag(p1) == 8
                && dig(p1) == 1
                && tag(pbig) == 8
                && dig(pbig) == 199_999
                && tag(pneg) != 1
                && tag(pneg) != 8
                && tag(p2d) != 1
                && tag(p2d) != 8;
        }
        if !p0.is_null() { ffi::Py_DECREF(p0); }
        if !p1.is_null() { ffi::Py_DECREF(p1); }
        if !pbig.is_null() { ffi::Py_DECREF(pbig); }
        if !pneg.is_null() { ffi::Py_DECREF(pneg); }
        if !p2d.is_null() { ffi::Py_DECREF(p2d); }
        good
    };
    STATE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

#[cfg(not(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
#[inline]
fn pylong_inline_ok(_py: Python<'_>) -> bool {
    false
}

/// The id that is item `i` of a list of `n`. `None` if it is no id, maybe with
/// an exception set, or if the list has another length now: reading an object
/// that is no `int` (a NumPy scalar, say) runs the code of its class.
///
/// # Safety
/// The GIL is held, `list` is a list of `n > i` items, and the caller owns a
/// reference to it.
unsafe fn id_of_item(list: *mut pyo3::ffi::PyObject, n: usize, i: usize) -> Option<u32> {
    use pyo3::ffi;
    let item = ffi::PyList_GET_ITEM(list, i as ffi::Py_ssize_t);
    let val = if ffi::PyLong_Check(item) != 0 {
        ffi::PyLong_AsLongLong(item)
    } else {
        ffi::Py_INCREF(item);
        let val = ffi::PyLong_AsLongLong(item);
        ffi::Py_DECREF(item);
        if ffi::PyList_GET_SIZE(list) as usize != n {
            return None;
        }
        val
    };
    u32::try_from(val).ok()
}

/// Extract a plain Python `list[int]` into `dst` (writing `n` elements at `dst`,
/// which must have capacity `>= n`), using the self-verified inline `PyLong`
/// digit path with lookahead prefetching when available. Returns `true` on
/// success or `false` on any non-u32 / non-int element (clearing no PyErr).
#[inline]
/// `extract_pylist_u32_into`'s inline path alone, with no C-API calls, so a
/// worker thread may run it while the calling thread holds the GIL: false at
/// the first item that is not an exact `int` in `0..2^30`.
#[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
unsafe fn extract_pylist_u32_inline_only(list_ptr: *mut pyo3::ffi::PyObject, n: usize, dst: *mut u32) -> bool {
    use pyo3::ffi;
    let lt = &raw mut ffi::PyLong_Type;
    let known = int_pool::current().map_or(0, |p| p.read((*(list_ptr as *mut ffi::PyListObject)).ob_item, n, dst));
    for i in known..n {
        if i + 16 < n {
            chunk_table::prefetch(ffi::PyList_GET_ITEM(list_ptr, (i + 16) as ffi::Py_ssize_t) as *const u8);
        }
        let item = ffi::PyList_GET_ITEM(list_ptr, i as ffi::Py_ssize_t);
        if ffi::Py_TYPE(item) != lt {
            return false;
        }
        let tag = *(item as *const usize).add(2) & !4usize;
        if tag == 8 {
            *dst.add(i) = *(item as *const u32).add(6);
        } else if tag == 1 {
            *dst.add(i) = 0;
        } else {
            return false;
        }
    }
    true
}

unsafe fn extract_pylist_u32_into(
    list_ptr: *mut pyo3::ffi::PyObject,
    n: usize,
    dst: *mut u32,
    inline_long: bool,
) -> bool {
    #[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
    if inline_long {
        use pyo3::ffi;
        let lt = &raw mut ffi::PyLong_Type;
        // ids that `encode` returned; others need a look at the object
        let known = int_pool::current().map_or(0, |p| p.read((*(list_ptr as *mut ffi::PyListObject)).ob_item, n, dst));
        for i in known..n {
            if i + 16 < n {
                let pf = ffi::PyList_GET_ITEM(list_ptr, (i + 16) as ffi::Py_ssize_t);
                chunk_table::prefetch(pf as *const u8);
            }
            let item = ffi::PyList_GET_ITEM(list_ptr, i as ffi::Py_ssize_t);
            if ffi::Py_TYPE(item) == lt {
                let tag = *(item as *const usize).add(2) & !4usize;
                if tag == 8 {
                    *dst.add(i) = *(item as *const u32).add(6);
                    continue;
                }
                if tag == 1 {
                    *dst.add(i) = 0;
                    continue;
                }
            }
            let Some(id) = id_of_item(list_ptr, n, i) else { return false };
            *dst.add(i) = id;
        }
        return true;
    }
    let _ = inline_long;
    for i in 0..n {
        let Some(id) = id_of_item(list_ptr, n, i) else { return false };
        *dst.add(i) = id;
    }
    true
}

/// RAII guard for a CPython `Py_buffer` acquired via `PyObject_GetBuffer`.
struct PyBufGuard {
    view: pyo3::ffi::Py_buffer,
    active: bool,
}

impl Drop for PyBufGuard {
    fn drop(&mut self) {
        if self.active {
            unsafe { pyo3::ffi::PyBuffer_Release(&mut self.view) };
        }
    }
}

/// Borrowed rows of buffers from `Tokenizer::capped_chunks`.
fn chunk_rows(chunks: &[(Vec<u32>, Vec<usize>)]) -> Vec<&[u32]> {
    let mut rows = Vec::with_capacity(chunks.iter().map(|(_, ends)| ends.len()).sum());
    for (ids, ends) in chunks {
        let mut start = 0usize;
        for &end in ends {
            rows.push(&ids[start..end]);
            start = end;
        }
    }
    rows
}

/// Where rows of these lengths end, one after the other.
fn row_ends(counts: Vec<usize>) -> Vec<usize> {
    let mut end = 0usize;
    let next = |c| {
        end += c;
        end
    };
    counts.into_iter().map(next).collect()
}

/// `numpy.ndarray`, for the method `who`.
fn ndarray<'py>(py: Python<'py>, who: &str) -> PyResult<&'py Bound<'py, PyAny>> {
    static NDARRAY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let missing = |_| PyValueError::new_err(format!("{who} requires numpy (pip install numpy)"));
    NDARRAY.import(py, "numpy", "ndarray").map_err(missing)
}

/// A numpy array of this shape on `buf`, without a copy (the array keeps it alive).
fn np_array<'py>(py: Python<'py>, who: &str, buf: TokenBuffer, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    let dtype = match buf.owned {
        Owned::U8(..) => intern!(py, "uint8"),
        Owned::U16(..) => intern!(py, "uint16"),
        Owned::U32(..) => intern!(py, "uint32"),
        Owned::I64(..) => intern!(py, "int64"),
    };
    ndarray(py, who)?.call1((PyTuple::new(py, shape)?, dtype, Bound::new(py, buf)?))
}

/// All ids in one array, and where the rows begin (the last item: the end).
fn flat_dict<'py>(py: Python<'py>, who: &str, data: TokenBuffer, counts: &[usize]) -> PyResult<Bound<'py, PyDict>> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0i64);
    let mut total = 0usize;
    for &c in counts {
        total += c;
        offsets.push(total as i64);
    }
    let size = match data.owned {
        Owned::U16(..) => 2,
        _ => 4,
    };
    let n = data.bytes / size;
    let out = PyDict::new(py);
    out.set_item("data", np_array(py, who, data, &[n])?)?;
    out.set_item("offsets", np_array(py, who, TokenBuffer::new_i64(offsets), &[counts.len() + 1])?)?;
    Ok(out)
}

/// The item of a list that holds nothing but one `str`.
fn only_str<'py>(texts: &Bound<'py, PyAny>) -> Option<Bound<'py, PyAny>> {
    let list = texts.cast_exact::<PyList>().ok().filter(|l| l.len() == 1)?;
    list.get_item(0).ok().filter(|x| x.is_exact_instance_of::<PyString>())
}

/// A tuple as a list, which the fast readers of ids take; anything else as it is.
fn tuple_as_list<'py>(x: &Bound<'py, PyAny>) -> Bound<'py, PyAny> {
    match x.is_exact_instance_of::<PyTuple>().then(|| x.cast::<PyTuple>()) {
        Some(Ok(t)) => t.to_list().into_any(),
        _ => x.clone(),
    }
}

/// The rows of a batch with one or two texts each, as a post-processor makes
/// them: `parts[0]`, the first text, `parts[1]`, the second one, `parts[2]`.
struct PairRows<'a> {
    first: Vec<&'a [u32]>,
    second: Vec<&'a [u32]>,
    parts: [&'a [u32]; 3],
    /// type ids of `parts[0]`, the first text, `parts[1]`, ...
    kinds: &'a [u32],
    /// length to fill up to, value, and whether at the start
    pad: (usize, u32, bool),
}

impl PairRows<'_> {
    fn len(&self, r: usize) -> usize {
        self.parts.iter().map(|p| p.len()).sum::<usize>() + self.first[r].len() + self.second[r].len()
    }

    /// All rows, one after the other, as `row(out, r)` writes each one and with
    /// `fill` up to the length `pad` asks for.
    fn lay<T: Copy>(&self, fill: T, row: impl Fn(&mut Vec<T>, usize)) -> Vec<T> {
        let (width, _, left) = self.pad;
        let mut out = spare::vec((0..self.first.len()).map(|r| self.len(r).max(width)).sum()).0;
        for r in 0..self.first.len() {
            let gap = width.saturating_sub(self.len(r));
            let (before, after) = if left { (gap, 0) } else { (0, gap) };
            out.extend(std::iter::repeat_n(fill, before));
            row(&mut out, r);
            out.extend(std::iter::repeat_n(fill, after));
        }
        out
    }

    fn ids<T: Copy + From<u32>>(&self) -> Vec<T> {
        self.lay(self.pad.1.into(), |out, r| {
            for part in [self.parts[0], self.first[r], self.parts[1], self.second[r], self.parts[2]] {
                out.extend(part.iter().map(|&t| T::from(t)));
            }
        })
    }

    fn mask<T: Copy + From<u32>>(&self) -> Vec<T> {
        self.lay(0.into(), |out, r| out.extend(std::iter::repeat_n(T::from(1), self.len(r))))
    }

    fn type_ids<T: Copy + From<u32>>(&self) -> Vec<T> {
        let (a, b) = (self.parts[0].len(), self.parts[0].len() + 1 + self.parts[1].len());
        self.lay(0.into(), |out, r| {
            for (k, &kind) in self.kinds.iter().enumerate() {
                let n = if k == a { self.first[r].len() } else if k == b { self.second[r].len() } else { 1 };
                out.extend(std::iter::repeat_n(T::from(kind), n));
            }
        })
    }
}

/// One-dimensional integer arrays: where each one's items are, how many, and
/// of which type. They stay in place while this lives.
struct IntRows {
    rows: Vec<(usize, usize, IntBufKind)>,
    _held: Vec<PyBufGuard>,
}

impl IntRows {
    /// The items of `list`; `None` if one of them is something else.
    unsafe fn of(py: Python<'_>, list: *mut pyo3::ffi::PyObject) -> Option<Self> {
        use pyo3::ffi;
        let n = ffi::PyList_GET_SIZE(list) as usize;
        let mut rows = Vec::with_capacity(n);
        // (never grows: a `Py_buffer` may point into itself)
        let mut held: Vec<PyBufGuard> = Vec::with_capacity(n);
        for r in 0..n {
            // (a class may have Python code for this, which may change the list)
            if ffi::PyList_GET_SIZE(list) as usize != n {
                return None;
            }
            let item = Bound::from_borrowed_ptr(py, ffi::PyList_GET_ITEM(list, r as ffi::Py_ssize_t));
            let o = item.as_ptr();
            if ffi::PyObject_CheckBuffer(o) == 0 {
                return None;
            }
            held.push(PyBufGuard { view: std::mem::zeroed(), active: false });
            let g = held.last_mut()?;
            if ffi::PyObject_GetBuffer(o, &mut g.view, ffi::PyBUF_ND | ffi::PyBUF_STRIDES | ffi::PyBUF_FORMAT) != 0 {
                ffi::PyErr_Clear();
                return None;
            }
            g.active = true;
            let v = &g.view;
            if v.ndim != 1 || v.shape.is_null() || ffi::PyBuffer_IsContiguous(v, b'C' as std::os::raw::c_char) == 0 {
                return None;
            }
            rows.push((v.buf as usize, *v.shape as usize, classify_int_buffer(v)?));
        }
        Some(Self { rows, _held: held })
    }
}

#[derive(Clone, Copy)]
enum IntBufKind {
    U32,
    I32,
    I64,
    U64,
    U16,
    I16,
}

/// Inspect a `Py_buffer`'s format string + itemsize and return its native-endian
/// integer element kind (if supported for zero-copy / bulk decode).
unsafe fn classify_int_buffer(view: &pyo3::ffi::Py_buffer) -> Option<IntBufKind> {
    if view.buf.is_null() {
        return None;
    }
    let fmt = if view.format.is_null() {
        b"B".as_slice()
    } else {
        std::ffi::CStr::from_ptr(view.format).to_bytes()
    };
    let code = match fmt {
        [c] => *c,
        [b'@' | b'=', c] => *c,
        [b'<', c] if cfg!(target_endian = "little") => *c,
        [b'>', c] if cfg!(target_endian = "big") => *c,
        _ => return None,
    };
    match (code, view.itemsize) {
        (b'I' | b'L', 4) => Some(IntBufKind::U32),
        (b'i' | b'l', 4) => Some(IntBufKind::I32),
        (b'q' | b'l', 8) => Some(IntBufKind::I64),
        (b'Q' | b'L', 8) => Some(IntBufKind::U64),
        (b'H', 2) => Some(IntBufKind::U16),
        (b'h', 2) => Some(IntBufKind::I16),
        _ => None,
    }
}

/// Copy `count` typed integer elements from `src` into `dst` (`Vec<u32>`),
/// checking non-negative / `<= u32::MAX` bounds. Returns `false` if out-of-range.
unsafe fn copy_int_buf_to_u32(src: *const u8, count: usize, kind: IntBufKind, dst: &mut Vec<u32>) -> bool {
    dst.clear();
    dst.reserve(count);
    let out = dst.as_mut_ptr();
    match kind {
        IntBufKind::U32 => {
            std::ptr::copy_nonoverlapping(src as *const u32, out, count);
        }
        IntBufKind::I32 => {
            let p = src as *const i32;
            let mut neg = 0i32;
            for i in 0..count {
                let v = *p.add(i);
                neg |= v;
                *out.add(i) = v as u32;
            }
            if neg < 0 {
                return false;
            }
        }
        IntBufKind::I64 => {
            let p = src as *const i64;
            let mut bad = 0u64;
            for i in 0..count {
                let v = *p.add(i);
                bad |= (v as u64) >> 32;
                *out.add(i) = v as u32;
            }
            if bad != 0 {
                return false;
            }
        }
        IntBufKind::U64 => {
            let p = src as *const u64;
            let mut bad = 0u64;
            for i in 0..count {
                let v = *p.add(i);
                bad |= v >> 32;
                *out.add(i) = v as u32;
            }
            if bad != 0 {
                return false;
            }
        }
        IntBufKind::U16 => {
            let p = src as *const u16;
            for i in 0..count {
                *out.add(i) = *p.add(i) as u32;
            }
        }
        IntBufKind::I16 => {
            let p = src as *const i16;
            let mut neg = 0i16;
            for i in 0..count {
                let v = *p.add(i);
                neg |= v;
                *out.add(i) = v as u32;
            }
            if neg < 0 {
                return false;
            }
        }
    }
    dst.set_len(count);
    true
}

#[inline]
fn decode_bytelevel_into(s: &str, c2b: &[u16; 324], out: &mut Vec<u8>) {
    for ch in s.chars() {
        let cp = ch as usize;
        if cp < 324 {
            let v = c2b[cp];
            if v != u16::MAX {
                out.push(v as u8);
                continue;
            }
        }
        let mut buf = [0u8; 4];
        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
    }
}

/// Decode a byte_fallback (SentencePiece) vocab token directly into `out`:
/// `<0xXX>` -> that byte, U+2581 -> space, otherwise the token's UTF-8 bytes.
#[inline]
fn decode_byte_fallback_into(s: &str, out: &mut Vec<u8>) {
    let b = s.as_bytes();
    if b.len() == 6 && &b[..3] == b"<0x" && b[5] == b'>' {
        if let Ok(v) = u8::from_str_radix(&s[3..5], 16) {
            out.push(v);
            return;
        }
    }
    if s.contains('\u{2581}') {
        for ch in s.chars() {
            if ch == '\u{2581}' {
                out.push(b' ');
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    } else {
        out.extend_from_slice(b);
    }
}

/// Zero-copy streaming deserialization of HuggingFace `tokenizer.json`:
/// avoids building a 200K-node `BTreeMap<String, serde_json::Value>` and
/// eliminates ~600K heap allocations while resolving merges on the fly.
#[derive(serde::Deserialize)]
struct RawAddedToken {
    id: Option<u64>,
    content: Option<String>,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    single_word: bool,
}

#[derive(Eq, PartialEq, Hash)]
struct BorrowedStr<'a>(std::borrow::Cow<'a, str>);

impl BorrowedStr<'_> {
    #[inline]
    fn as_str(&self) -> &str {
        self.0.as_ref()
    }
}

impl std::borrow::Borrow<str> for BorrowedStr<'_> {
    #[inline]
    fn borrow(&self) -> &str {
        self.0.as_ref()
    }
}

impl<'de: 'a, 'a> serde::Deserialize<'de> for BorrowedStr<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Vis<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> serde::de::Visitor<'de> for Vis<'a> {
            type Value = BorrowedStr<'a>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a string")
            }
            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(BorrowedStr(std::borrow::Cow::Borrowed(v)))
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BorrowedStr(std::borrow::Cow::Owned(v.to_owned())))
            }
            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(BorrowedStr(std::borrow::Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(Vis(std::marker::PhantomData))
    }
}

struct RawModel<'a> {
    model_type: Option<String>,
    vocab: Option<FxHashMap<BorrowedStr<'a>, u32>>,
    max_id: u32,
    merges: Vec<(u32, u32, u32)>,
    has_merges: bool,
    byte_fallback: bool,
    ignore_merges: bool,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
}

struct VocabSeed<'m, 'a> {
    vocab: &'m mut FxHashMap<BorrowedStr<'a>, u32>,
    max_id: &'m mut u32,
}

impl<'de: 'a, 'a> serde::de::DeserializeSeed<'de> for VocabSeed<'_, 'a> {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        struct Vis<'m, 'a>(&'m mut FxHashMap<BorrowedStr<'a>, u32>, &'m mut u32);
        impl<'de: 'a, 'a> serde::de::Visitor<'de> for Vis<'_, 'a> {
            type Value = ();
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("the vocabulary of a BPE model (tuetoken supports no other models)")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
                if let Some(sz) = map.size_hint() {
                    self.0.reserve(sz);
                }
                while let Some((k, id_u64)) = map.next_entry::<BorrowedStr<'a>, u64>()? {
                    let id = id_u64 as u32;
                    if id > *self.1 {
                        *self.1 = id;
                    }
                    self.0.insert(k, id);
                }
                Ok(())
            }
        }
        deserializer.deserialize_map(Vis(self.vocab, self.max_id))
    }
}

enum MergeItem<'a> {
    Str(std::borrow::Cow<'a, str>),
    Pair(BorrowedStr<'a>, BorrowedStr<'a>),
    Other,
}

impl<'de: 'a, 'a> serde::Deserialize<'de> for MergeItem<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Vis<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> serde::de::Visitor<'de> for Vis<'a> {
            type Value = MergeItem<'a>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a merge string or 2-element string array")
            }
            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(MergeItem::Str(std::borrow::Cow::Borrowed(v)))
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(MergeItem::Str(std::borrow::Cow::Owned(v.to_owned())))
            }
            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(MergeItem::Str(std::borrow::Cow::Owned(v)))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let a = seq.next_element::<BorrowedStr<'a>>()?;
                let b = seq.next_element::<BorrowedStr<'a>>()?;
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                match (a, b) {
                    (Some(x), Some(y)) => Ok(MergeItem::Pair(x, y)),
                    _ => Ok(MergeItem::Other),
                }
            }
        }
        deserializer.deserialize_any(Vis(std::marker::PhantomData))
    }
}

struct MergesSeed<'m, 'a> {
    vocab: Option<&'m FxHashMap<BorrowedStr<'a>, u32>>,
    merges: &'m mut Vec<(u32, u32, u32)>,
    deferred: &'m mut Vec<(String, String)>,
}

impl<'de: 'a, 'a> serde::de::DeserializeSeed<'de> for MergesSeed<'_, 'a> {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        struct Vis<'m, 'a> {
            vocab: Option<&'m FxHashMap<BorrowedStr<'a>, u32>>,
            merges: &'m mut Vec<(u32, u32, u32)>,
            deferred: &'m mut Vec<(String, String)>,
        }
        impl<'de: 'a, 'a> serde::de::Visitor<'de> for Vis<'_, 'a> {
            type Value = ();
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a merges array")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
                let mut merged_buf = String::with_capacity(64);
                while let Some(item) = seq.next_element::<MergeItem<'a>>()? {
                    let pair: Option<(&str, &str)> = match &item {
                        MergeItem::Str(s) => s.split_once(' '),
                        MergeItem::Pair(a, b) => Some((a.as_str(), b.as_str())),
                        MergeItem::Other => None,
                    };
                    if let Some((t1s, t2s)) = pair {
                        if let Some(vocab) = self.vocab {
                            if let (Some(&t1), Some(&t2)) = (vocab.get(t1s), vocab.get(t2s)) {
                                merged_buf.clear();
                                merged_buf.push_str(t1s);
                                merged_buf.push_str(t2s);
                                if let Some(&tg) = vocab.get(merged_buf.as_str()) {
                                    self.merges.push((t1, t2, tg));
                                }
                            }
                        } else {
                            self.deferred.push((t1s.to_owned(), t2s.to_owned()));
                        }
                    }
                }
                Ok(())
            }
        }
        deserializer.deserialize_seq(Vis {
            vocab: self.vocab,
            merges: self.merges,
            deferred: self.deferred,
        })
    }
}

impl<'de: 'a, 'a> serde::Deserialize<'de> for RawModel<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Vis<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> serde::de::Visitor<'de> for Vis<'a> {
            type Value = RawModel<'a>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a tokenizer model object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<RawModel<'a>, A::Error> {
                let mut model_type: Option<String> = None;
                let mut vocab: Option<FxHashMap<BorrowedStr<'a>, u32>> = None;
                let mut max_id = 0u32;
                let mut merges: Vec<(u32, u32, u32)> = Vec::new();
                let mut deferred_merges: Vec<(String, String)> = Vec::new();
                let mut has_merges = false;
                let mut byte_fallback = false;
                let mut ignore_merges = false;
                let mut continuing_subword_prefix: Option<String> = None;
                let mut end_of_word_suffix: Option<String> = None;
                while let Some(key) = map.next_key::<BorrowedStr<'a>>()? {
                    match key.as_str() {
                        "type" => {
                            model_type = map.next_value::<Option<String>>()?;
                        }
                        "vocab" => {
                            if let Some(ref mt) = model_type {
                                if mt != "BPE" {
                                    let _ = map.next_value::<serde::de::IgnoredAny>()?;
                                    continue;
                                }
                            }
                            let mut v = FxHashMap::with_capacity_and_hasher(65536, Default::default());
                            map.next_value_seed(VocabSeed { vocab: &mut v, max_id: &mut max_id })?;
                            vocab = Some(v);
                        }
                        "merges" => {
                            has_merges = true;
                            map.next_value_seed(MergesSeed {
                                vocab: vocab.as_ref(),
                                merges: &mut merges,
                                deferred: &mut deferred_merges,
                            })?;
                        }
                        "byte_fallback" => {
                            byte_fallback = map.next_value::<Option<bool>>()?.unwrap_or(false);
                        }
                        "ignore_merges" => {
                            ignore_merges = map.next_value::<Option<bool>>()?.unwrap_or(false);
                        }
                        "continuing_subword_prefix" => {
                            continuing_subword_prefix = map.next_value::<Option<String>>()?;
                        }
                        "end_of_word_suffix" => {
                            end_of_word_suffix = map.next_value::<Option<String>>()?;
                        }
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                if !deferred_merges.is_empty() {
                    if let Some(ref v) = vocab {
                        let mut buf = String::with_capacity(64);
                        merges.reserve(deferred_merges.len());
                        for (t1s, t2s) in &deferred_merges {
                            if let (Some(&t1), Some(&t2)) = (v.get(t1s.as_str()), v.get(t2s.as_str())) {
                                buf.clear();
                                buf.push_str(t1s);
                                buf.push_str(t2s);
                                if let Some(&tg) = v.get(buf.as_str()) {
                                    merges.push((t1, t2, tg));
                                }
                            }
                        }
                    }
                    deferred_merges.clear();
                }
                Ok(RawModel {
                    model_type,
                    vocab,
                    max_id,
                    merges,
                    has_merges,
                    byte_fallback,
                    ignore_merges,
                    continuing_subword_prefix,
                    end_of_word_suffix,
                })
            }
        }
        deserializer.deserialize_map(Vis(std::marker::PhantomData))
    }
}

#[derive(serde::Deserialize)]
struct RawTokenizerJson<'a> {
    #[serde(borrow)]
    model: Option<RawModel<'a>>,
    #[serde(default)]
    normalizer: Option<Value>,
    #[serde(default)]
    pre_tokenizer: Option<Value>,
    #[serde(default)]
    decoder: Option<Value>,
    #[serde(default)]
    post_processor: Option<Value>,
    #[serde(default)]
    added_tokens: Option<Vec<RawAddedToken>>,
}

/// Compact metadata extracted during `Tokenizer::new` so `AutoTokenizer` skips
/// re-parsing the full 12+ MB `tokenizer.json` in Python.
struct AutoMeta {
    added_tokens: Vec<(String, u32, bool, bool, bool)>,
    post_processor_json: Option<String>,
    prepend_scheme: String,
    known_token_ids: Vec<(String, u32)>,
    // An added token that only counts where it stands alone, which we do not have
    single_word: Option<String>,
}

fn detect_prepend_scheme_str(pre: &Value, norm: &Value) -> String {
    fn find_ms(p: &Value) -> Option<&Value> {
        match p.get("type").and_then(|v| v.as_str()) {
            Some("Metaspace") => Some(p),
            Some("Sequence") => p
                .get("pretokenizers")
                .and_then(|v| v.as_array())
                .and_then(|a| a.iter().find(|x| x.get("type").and_then(|v| v.as_str()) == Some("Metaspace"))),
            _ => None,
        }
    }
    if let Some(ms) = find_ms(pre) {
        return ms
            .get("prepend_scheme")
            .and_then(|v| v.as_str())
            .unwrap_or("always")
            .to_string();
    }
    let has_prepend = |st: &Value| {
        st.get("type").and_then(|v| v.as_str()) == Some("Prepend")
            && st.get("prepend").and_then(|v| v.as_str()) == Some("\u{2581}")
    };
    let has_prepend_norm = if norm.get("type").and_then(|v| v.as_str()) == Some("Sequence") {
        norm.get("normalizers")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().any(has_prepend))
            .unwrap_or(false)
    } else {
        has_prepend(norm)
    };
    if has_prepend_norm {
        "always".to_string()
    } else {
        "none".to_string()
    }
}

/// SentencePiece decoders end with `Strip{content:" ", start:1}` — strip the one
/// leading space the metaspace prepend added back (matches C/HF decode).
fn detect_decode_strip(dec: &Value) -> bool {
    if dec.is_null() {
        return false;
    }
    let is_strip = |p: &Value| {
        p.get("type").and_then(|v| v.as_str()) == Some("Strip")
            && p.get("content").and_then(|v| v.as_str()) == Some(" ")
    };
    if is_strip(dec) {
        return true;
    }
    if dec.get("type").and_then(|v| v.as_str()) == Some("Sequence") {
        if let Some(arr) = dec.get("decoders").and_then(|v| v.as_array()) {
            return arr.iter().any(is_strip);
        }
    }
    false
}

/// True if `val` (a pre_tokenizer or decoder JSON node) contains a `ByteLevel` stage.
fn contains_bytelevel(val: &Value, list_key: &str) -> bool {
    match val.get("type").and_then(|v| v.as_str()) {
        Some("ByteLevel") => true,
        Some("Sequence") => val
            .get(list_key)
            .and_then(|v| v.as_array())
            .map(|a| a.iter().any(|x| contains_bytelevel(x, list_key)))
            .unwrap_or(false),
        _ => false,
    }
}

/// Normalize literal CR/LF bytes inside a regex pattern string to `\\r`/`\\n`
/// so JSON strings using raw `\n` and escaped `\\n` compare identically.
fn norm_regex_escapes(pat: &str) -> String {
    let mut out = String::with_capacity(pat.len());
    for ch in pat.chars() {
        match ch {
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// Parse an exact digit-branch pattern for `Pretok::Generic` / `Pretok::CamelCase`.
/// Returns `Some(max_digits)` (`0` = unlimited, `1` = single digit, `3` = up to 3).
fn parse_exact_digit_branch(s: &str) -> Option<u32> {
    match s {
        r"\p{N}{1,3}" | r"\p{N}{1,3}+" => Some(3),
        r"\p{N}" | r"\p{N}{1}" => Some(1),
        r"\p{N}+" | r"\p{N}++" => Some(0),
        _ => None,
    }
}

/// Match an exact proven-equivalent whitespace tail for `Generic` / `CamelCase`.
/// Note: `\s*[\r\n]` equals `\s*[\r\n]+` because `[\r\n] ⊂ \s` and `\s*` is greedy;
/// `\s++$` before `\s*[\r\n]` only triggers at EOF with no trailing newline, where
/// `\s+` already consumes the entire trailing whitespace run.
fn is_exact_ws_tail(s: &str) -> bool {
    matches!(
        s,
        r"\s*[\r\n]+|\s+(?!\S)|\s+"
            | r"\s*[\r\n]|\s+(?!\S)|\s+"
            | r"\s++$|\s*[\r\n]|\s+(?!\S)|\s"
            | r"\s++$|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
}

/// Strictly match a single `Split` regex string to one of the hand-written
/// `pretok` / `blockscan` grammars (`Pretok`). Used both by `detect_pretok`
/// (to dispatch top-level models to SIMD `blockscan`) and by `PretokPipe`
/// (to accelerate any `Split` stage inside a multi-stage `Sequence`, such as
/// `Falcon-H1`'s `[Punctuation, Split(CamelCase), ByteLevel, Split([0-9])]`).
pub(crate) fn match_fast_split_regex(raw_pat: &str) -> Option<Pretok> {
    let pat = norm_regex_escapes(raw_pat);

    // 1. Canonical GPT-2 / r50k / p50k plain-word grammar.
    if matches!(
        pat.as_str(),
        r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
            | r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s+"
            | r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"
    ) {
        return Some(Pretok::Word(false));
    }

    // 2. Generic family (cl100k, Llama-3, Qwen2.5/3/3.6, SmolLM3, GLM, OLMo, Phi-4, ...).
    let rest_after_contr = pat
        .strip_prefix(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|")
        .or_else(|| pat.strip_prefix(r"'(?i:[sdmt]|ll|ve|re)|"));
    if let Some(rest) = rest_after_contr {
        // Plain letter class (`marks = false`) vs mark-inclusive (`marks = true`).
        let (marks, rest) = if let Some(r) = rest
            .strip_prefix(r"[^\r\n\p{L}\p{N}]?\p{L}+|")
            .or_else(|| rest.strip_prefix(r"[^\r\n\p{L}\p{N}]?+\p{L}+|"))
            .or_else(|| rest.strip_prefix(r"[^\r\n\p{L}\p{N}]?+\p{L}++|"))
        {
            (false, r)
        } else {
            (true, rest.strip_prefix(r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|")?)
        };
        let (dig_part, rest) = rest.split_once('|')?;
        let max_digits = parse_exact_digit_branch(dig_part)?;
        let (no_nl, rest) = if marks {
            if let Some(r) = rest.strip_prefix(r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|") {
                (false, r)
            } else {
                let r = rest
                    .strip_prefix(r" ?[^\s\p{L}\p{M}\p{N}\r\n]+|")
                    .or_else(|| rest.strip_prefix(r" ?[^\s\p{L}\p{M}\p{N}]+|"))?;
                (true, r)
            }
        } else if let Some(r) = rest
            .strip_prefix(r" ?[^\s\p{L}\p{N}]+[\r\n]*|")
            .or_else(|| rest.strip_prefix(r" ?[^\s\p{L}\p{N}]++[\r\n]*|"))
            .or_else(|| rest.strip_prefix(r" ?[^\s\p{L}\p{N}]++[\r\n]*+|"))
        {
            (false, r)
        } else {
            let r = rest
                .strip_prefix(r" ?[^\s\p{L}\p{N}\r\n]+|")
                .or_else(|| rest.strip_prefix(r" ?[^\s\p{L}\p{N}]+|"))?;
            (true, r)
        };
        if is_exact_ws_tail(rest) {
            return Some(Pretok::Generic { max_digits, marks, no_nl });
        }
        return None;
    }

    // 3. CamelCase family (o200k, gpt-oss, Llama-4, MiniMax, Phi-4-mini,
    //    Mistral Nemo/Small/Devstral/Magistral/Tekken, Nemotron-Nano).
    const CAMEL_CONTR: &str = concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    );
    const CAMEL_NO_CONTR: &str = concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    );
    let (contractions, rest) = if let Some(r) = pat.strip_prefix(CAMEL_CONTR) {
        (true, r)
    } else {
        (false, pat.strip_prefix(CAMEL_NO_CONTR)?)
    };
    let (dig_part, rest) = rest.split_once('|')?;
    let max_digits = parse_exact_digit_branch(dig_part)?;
    let rest = rest.strip_prefix(r" ?[^\s\p{L}\p{N}]+[\r\n/]*|")?;
    if is_exact_ws_tail(rest) {
        return Some(Pretok::CamelCase { contractions, max_digits });
    }
    None
}

/// Strictly match a ByteLevel pre-tokenizer to one of the hand-written SIMD
/// `blockscan` grammars (`Pretok`). Returns `None` on ANY deviation — e.g.,
/// `add_prefix_space: true`, custom symbol/newline rules like Seed-Coder's
/// ` ?[^\s\p{L}\p{N}\r\n]+`, multi-stage pipelines, or non-equivalent behaviors —
/// so unrecognized models seamlessly route to the exact universal `PretokPipe`
/// instead of silently mistokenizing.
fn detect_pretok(pre: &Value) -> Option<Pretok> {
    let t = pre.get("type")?.as_str()?;
    if t == "ByteLevel" {
        let aps = pre.get("add_prefix_space").and_then(|v| v.as_bool()).unwrap_or(false);
        let use_regex = pre.get("use_regex").and_then(|v| v.as_bool()).unwrap_or(true);
        return if !aps && use_regex { Some(Pretok::Word(false)) } else { None };
    }
    if t != "Sequence" {
        return None;
    }
    let pts = pre.get("pretokenizers")?.as_array()?;
    if pts.len() != 2 {
        return None;
    }
    // Second stage MUST be ByteLevel with add_prefix_space == false.
    if pts[1].get("type").and_then(|v| v.as_str()) != Some("ByteLevel") {
        return None;
    }
    let bl_aps = pts[1].get("add_prefix_space").and_then(|v| v.as_bool()).unwrap_or(false);
    let bl_use_regex = pts[1].get("use_regex").and_then(|v| v.as_bool()).unwrap_or(true);
    if bl_aps {
        return None;
    }

    match pts[0].get("type").and_then(|v| v.as_str())? {
        "Digits" => {
            let indiv = pts[0]
                .get("individual_digits")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            // `[Digits(individual_digits=true), ByteLevel(add_prefix_space=false, use_regex=true)]`
            if indiv && bl_use_regex {
                Some(Pretok::Word(true))
            } else {
                None
            }
        }
        "Split" => {
            // Double-splitting (`Split` followed by `ByteLevel(use_regex=true)`) must
            // go to `PretokPipe` so both stages compose accurately.
            if bl_use_regex {
                return None;
            }
            // All grammars matched below are total (every non-empty byte is matched),
            // so `Isolated + invert=false` and `Removed + invert=true` are identical.
            let beh = pts[0].get("behavior").and_then(|v| v.as_str()).unwrap_or("Isolated");
            let inv = pts[0].get("invert").and_then(|v| v.as_bool()).unwrap_or(false);
            let total_ok = (beh == "Isolated" && !inv) || (beh == "Removed" && inv);
            if !total_ok {
                return None;
            }
            let raw_pat = pts[0].get("pattern")?.get("Regex")?.as_str()?;
            match_fast_split_regex(raw_pat)
        }
        _ => None,
    }
}

/// Recognize the exact DeepSeek-V3/R1/V3.1/V4 pre-tokenizer: a 3-stage Isolated Split
/// sequence (`\p{N}{1,3}`, a CJK/kana run, then the mark-inclusive main pattern)
/// followed by a non-regex ByteLevel. Matched byte-exact and fail-closed: any
/// deviation returns false and the model takes the universal `PretokPipe` instead.
/// When it matches, `cjk::chunk_ranges` reproduces it ~10x faster. See src/cjk.rs.
fn is_cjk_pretok(pre: &Value) -> bool {
    const STAGE1: &str = "\\p{N}{1,3}";
    const STAGE2: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
    const STAGE3: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
    if pre.get("type").and_then(|v| v.as_str()) != Some("Sequence") {
        return false;
    }
    let pts = match pre.get("pretokenizers").and_then(|v| v.as_array()) {
        Some(a) => a,
        None => return false,
    };
    if pts.len() != 4 {
        return false;
    }
    let is_split = |pt: &Value, expect: &str| {
        pt.get("type").and_then(|v| v.as_str()) == Some("Split")
            && pt.get("behavior").and_then(|v| v.as_str()) == Some("Isolated")
            && !pt.get("invert").and_then(|v| v.as_bool()).unwrap_or(false)
            && pt.get("pattern").and_then(|p| p.get("Regex")).and_then(|v| v.as_str())
                == Some(expect)
    };
    is_split(&pts[0], STAGE1)
        && is_split(&pts[1], STAGE2)
        && is_split(&pts[2], STAGE3)
        && pts[3].get("type").and_then(|v| v.as_str()) == Some("ByteLevel")
        && !pts[3].get("add_prefix_space").and_then(|v| v.as_bool()).unwrap_or(false)
        && !pts[3].get("use_regex").and_then(|v| v.as_bool()).unwrap_or(true)
}

/// Zero-allocation SIMD SentencePiece fast-path mode (enabled only when
/// load-time verification proves `safe_meta_split == Some('▁')` and the
/// normalizer/pre-tokenizer strictly match one of the standard SP metaspace
/// pipelines). Keeps 1-byte `' '` as a lossless surrogate for 3-byte `'▁'`
/// across `ChunkTable`, `SharedTable`, and `SharedLongTable`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SpFastMeta {
    None,
    /// `norm = [Prepend("▁"), Replace(" ", "▁")]`, `pre = None` (Phi-3.5, Llama-2, SOLAR, Zamba2).
    NormPrependAlways,
    /// `norm = [Replace(" ", "▁")]`, `pre = None | Split(" ", MergedWithPrevious)` (Yi-1.5, Gemma-2/3, ERNIE-4.5).
    NormNoPrepend,
    /// `norm = None`, `pre = Metaspace("▁", split=false, prepend_scheme)` (Mistral-7B-v0.3, Nemotron-Mini).
    Metaspace { prepend_scheme: u8 },
}

fn detect_sp_fast_meta(
    byte_fallback: bool,
    ignore_merges: bool,
    has_eow: bool,
    sp_split_ok: bool,
    normalizer: &norm::Normalizer,
    pretok_pipe: Option<&pretok_pipe::PretokPipe>,
    pre: &Value,
) -> SpFastMeta {
    if !byte_fallback || ignore_merges || has_eow || !sp_split_ok {
        return SpFastMeta::None;
    }
    match (normalizer.sp_metaspace_kind(), pretok_pipe) {
        (1, None) => SpFastMeta::NormPrependAlways,
        (2, None) => SpFastMeta::NormNoPrepend,
        (2, Some(_))
            if pre.get("type").and_then(|v| v.as_str()) == Some("Split")
                && pre.get("pattern").and_then(|p| p.get("String")).and_then(|v| v.as_str())
                    == Some(" ")
                && pre.get("behavior").and_then(|v| v.as_str()) == Some("MergedWithPrevious")
                && !pre.get("invert").and_then(|v| v.as_bool()).unwrap_or(false) =>
        {
            SpFastMeta::NormNoPrepend
        }
        (0, Some(pipe)) if normalizer.is_identity() => match pipe.single_unsplit_u2581_prepend() {
            Some(ps) => SpFastMeta::Metaspace { prepend_scheme: ps },
            None => SpFastMeta::None,
        },
        _ => SpFastMeta::None,
    }
}

/// Analyze all merges producing tokens with internal `'▁'` (after leading `'▁'`s).
/// Returns `(safe_unconditional, sp_split_ok, cross_prev_mask)`:
/// - `safe_unconditional`: true iff ZERO merges contain an internal `'▁'`.
/// - `sp_split_ok`: true iff `meta_split_cand == Some('▁')` and `<= 16` distinct
///   bytes ever precede an internal `'▁'` in any merge target (e.g. Gemma-3 has 1: `'>'`).
/// - `cross_prev_mask`: 256-bit set of bytes `c` that appear immediately before `' '`
///   in any decoded internal-`'▁'` merge target (sound superset of cross-space merges).
fn analyze_sp_cross_prev(
    meta_split_cand: Option<char>,
    merges: &[(u32, u32, u32)],
    has_internal_ms: &[bool],
    byte_arena: &[u8],
    byte_span: &[(u32, u32)],
) -> (Option<char>, bool, [u64; 4]) {
    let Some(rep) = meta_split_cand else {
        return (None, false, [0u64; 4]);
    };
    let n = has_internal_ms.len();
    let mut any_internal = false;
    let mut cross = [0u64; 4];
    let mut can_guard = rep == '\u{2581}';
    for &(_, _, tg) in merges {
        let tgi = tg as usize;
        if tgi < n && has_internal_ms[tgi] {
            any_internal = true;
            if !can_guard {
                break;
            }
            if tgi >= byte_span.len() {
                can_guard = false;
                break;
            }
            let (off, len) = byte_span[tgi];
            if len == 0 {
                can_guard = false;
                break;
            }
            let b = &byte_arena[off as usize..(off + len) as usize];
            let mut found_edge = false;
            for j in 1..b.len() {
                if b[j] == b' ' && b[j - 1] != b' ' {
                    let prev = b[j - 1] as usize;
                    cross[prev >> 6] |= 1u64 << (prev & 63);
                    found_edge = true;
                }
            }
            if !found_edge {
                can_guard = false;
                break;
            }
        }
    }
    if !any_internal {
        return (Some(rep), rep == '\u{2581}', [0u64; 4]);
    }
    let cnt: u32 = cross.iter().map(|w| w.count_ones()).sum();
    let sp_ok = can_guard && cnt <= 16;
    (None, sp_ok, if sp_ok { cross } else { [0u64; 4] })
}

/// Pre-tokenizer dispatch mode selected once at load time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FastPretok {
    /// Hand-written 64B SIMD `blockscan` + 256-deep pipelined `SharedTable` path.
    BlockScan,
    /// Hand-written 3-stage DeepSeek-V3/R1 chunker (`src/cjk.rs`).
    Cjk,
    /// Universal composable HF pre-tokenizer pipeline (`src/pretok_pipe.rs`).
    Pipe,
    /// Null / empty pre-tokenizer (whole normalized text as one chunk).
    WholeText,
}

/// Default memory cap (MiB) of each tokenizer's shared learned-chunk table.
/// It starts at 512 KiB and grows only as new distinct chunks are seen.
const DEFAULT_CACHE_MIB: usize = 128;

/// Documents at least this long are encoded as parallel segments.
const SPLIT_MIN: usize = 1 << 18;

/// Which BPE merge implementation to run. `Auto` picks the fastest exact merger
/// per chunk (`merge_bytes_into` for <=64B, O(n log n) `merge_canonical` for
/// longer chunks); `Stream`/`Scan` force one — used by the
/// `_encode_ordinary_stream`/`_encode_ordinary_scan` parity-test entry points.
#[derive(Clone, Copy, PartialEq)]
enum Merge {
    Auto,
    Stream,
    Scan,
}

/// Character-fold table: codepoint (< 0x10000) -> `token | mask_id << 32`
/// (`u64::MAX` = never folds), plus the per-character neighbour masks
/// `[left last-bytes (4 words), right first-bytes (4 words)]` that forbid it.
struct CharFold {
    table: Box<[u64]>,
    masks: Box<[[u64; 8]]>,
}

/// Fill `out` with `chunk`'s initial BPE symbols, folding each 2/3-byte UTF-8
/// character to one token where `Tokenizer::build_char_fold` proves it exact
/// for the neighbouring bytes, every other byte to its singleton. Returns the
/// number of symbols saved (0 = nothing folded; the caller then keeps its
/// byte-level fast path). Invalid
/// or overlong sequences never fold: the codepoint is range-checked first.
/// Any byte >= 0x80. Overlapping word loads (no byte loop): this runs on
/// every BPE miss, where a byte-by-byte scan cost ~3-7% of cold English.
#[inline(always)]
fn has_non_ascii(c: &[u8]) -> bool {
    const H: u64 = 0x8080_8080_8080_8080;
    let n = c.len();
    let p = c.as_ptr();
    // SAFETY: every load below lies within c[0..n].
    unsafe {
        if n >= 8 {
            let mut acc = (p.add(n - 8) as *const u64).read_unaligned();
            let mut i = 0;
            while i + 8 < n {
                acc |= (p.add(i) as *const u64).read_unaligned();
                i += 8;
            }
            acc & H != 0
        } else if n >= 4 {
            let a = (p as *const u32).read_unaligned() | (p.add(n - 4) as *const u32).read_unaligned();
            a & 0x8080_8080 != 0
        } else if n >= 2 {
            let a = (p as *const u16).read_unaligned() | *p.add(n - 1) as u16;
            a & 0x8080 != 0
        } else {
            n == 1 && *p >= 0x80
        }
    }
}

#[inline]
fn fold_chunk_into(chunk: &[u8], fold: &CharFold, singleton: &[i32; 256], out: &mut Vec<u32>) -> usize {
    #[inline(always)]
    fn bit(m: &[u64; 8], word: usize, b: u8) -> bool {
        (m[word + (b >> 6) as usize] >> (b & 63)) & 1 != 0
    }
    out.clear();
    out.reserve(chunk.len());
    let n = chunk.len();
    let mut saved = 0usize;
    let mut i = 0usize;
    while i < n {
        let b0 = chunk[i];
        if b0 >= 0xC2 && b0 < 0xF0 {
            let k = if b0 < 0xE0 { 2 } else { 3 };
            if i + k <= n
                && (chunk[i + 1] & 0xC0) == 0x80
                && (k == 2 || (chunk[i + 2] & 0xC0) == 0x80)
            {
                let cp = if k == 2 {
                    (((b0 & 0x1F) as u32) << 6) | (chunk[i + 1] & 0x3F) as u32
                } else {
                    (((b0 & 0x0F) as u32) << 12)
                        | (((chunk[i + 1] & 0x3F) as u32) << 6)
                        | (chunk[i + 2] & 0x3F) as u32
                };
                if k == 2 || (cp >= 0x800 && !(0xD800..0xE000).contains(&cp)) {
                    let e = fold.table[cp as usize];
                    if e != u64::MAX {
                        let m = &fold.masks[(e >> 32) as usize];
                        // A neighbour byte with no singleton is dropped by BPE, which
                        // makes the byte BEYOND it the real neighbour: never fold there.
                        let left_ok = i == 0
                            || (!bit(m, 0, chunk[i - 1]) && singleton[chunk[i - 1] as usize] >= 0);
                        let right_ok = i + k == n
                            || (!bit(m, 4, chunk[i + k]) && singleton[chunk[i + k] as usize] >= 0);
                        if left_ok && right_ok {
                            out.push(e as u32);
                            saved += k - 1;
                            i += k;
                            continue;
                        }
                    }
                }
            }
        }
        let t = singleton[b0 as usize];
        if t >= 0 {
            out.push(t as u32);
        }
        i += 1;
    }
    saved
}

/// Text to token ids and back, for one vocabulary.
///
///     Tokenizer("tokenizer.json")                       a file on disk
///     Tokenizer.from_pretrained("Qwen/Qwen3-8B")        a Hugging Face repo
///     Tokenizer.from_tiktoken("o200k_base")             an OpenAI encoding
///
/// This is the fast core: it reads special tokens in a text (`<|endoftext|>`)
/// as plain characters, like tiktoken's `encode_ordinary`. For special tokens,
/// chat templates and padding as in `transformers`, use `AutoTokenizer`.
///
/// Any number of threads can share one tokenizer. Long texts and larger batches
/// are encoded without the GIL, on all cores unless `num_threads` says
/// otherwise. Words it has seen are remembered (up to `cache_limit_mb`), which
/// makes later calls faster and never changes a result.
#[pyclass(module = "tuetoken")]
struct Tokenizer {
    kind: Pretok,
    fast_pretok: FastPretok,
    singleton: [i32; 256],
    singleton_u32: [u32; 256],
    /// byte tables of the many-words-at-once merge (`None`: not usable here)
    #[cfg(target_arch = "x86_64")]
    x16: Option<Box<bpe::x16::ByteTables>>,
    /// Optional end-of-word singleton table for BPE models with `end_of_word_suffix`
    /// (e.g. `</w>` in CLIP/SDXL/FLUX): applied to the final byte of each chunk.
    singleton_eow: Option<[i32; 256]>,
    byte_fast: bool,
    map: bpe::MergeMap,
    raw_merges: Vec<(u32, u32, u32)>,
    stream: OnceLock<bpe::StreamTables>,
    /// Lazily built character-fold table (codepoint < 0x10000 -> token id, or
    /// u32::MAX): a 2/3-byte UTF-8 character whose bytes provably merge into one
    /// token before any byte can merge across its boundary enters BPE as that one
    /// symbol instead of 2-3 bytes (exact; see `build_char_fold`). `None` inside
    /// when the vocab is not eligible or nothing folds.
    char_fold: OnceLock<Option<CharFold>>,
    /// Lazily built exact cut-point filter for long runs of 3-byte characters
    /// (see `cut`); `None` inside when the vocab is not eligible.
    cut: OnceLock<Option<cut::Cut3>>,
    /// The same cut points for the vector pipeline.
    #[cfg(target_arch = "x86_64")]
    pair_cuts: OnceLock<Option<Box<cut::PairCuts>>>,
    // Decode: all token bytes in ONE contiguous arena (cache-friendly), indexed
    // by (offset, len) per token id — instead of a Vec<Vec<u8>> of scattered
    // heap allocations. Matches the C engine's vocab arena.
    byte_arena: Vec<u8>,
    byte_span: Vec<(u32, u32)>,
    c2b: [u16; 324],
    ignore_merges: bool,
    ignore_lookup: Option<FxHashMap<Box<[u8]>, u32>>,
    vocab_size: usize,
    // Composable HF normalizer & pre-tokenizer pipelines.
    normalizer: norm::Normalizer,
    pretok_pipe: Option<pretok_pipe::PretokPipe>,
    // --- SentencePiece / byte_fallback path ---
    byte_fallback: bool,
    // Proven-exact metaspace chunk split char (e.g. Some('▁')): set only when
    // load-time verification proves no merge crosses `(non-rep | rep)` boundaries.
    safe_meta_split: Option<char>,
    sp_fast_meta: SpFastMeta,
    /// 256-bit bitmap of bytes `c` that appear immediately before an internal `'▁'`
    /// in any merge target (e.g. `{ b'>' }` for Gemma-3's `">▁</"` merge). Any
    /// `(non-' ', ' ')` boundary where `prev` is NOT in this bitmap is mathematically
    /// proven uncrossable by BPE; boundaries where `prev` IS set stay unsplit.
    sp_cross_prev: [u64; 4],
    sp_has_cross: bool,
    sp_rep_id: i32,
    // char (codepoint) -> token id for single-character vocab tokens. ASCII goes
    // in the array (hot path), the rest in the map.
    char_ascii: [i32; 128],
    char_map: FxHashMap<u32, u32>,
    decode_strip_space: bool, // SentencePiece: strip one leading space on decode
    source_path: String,      // tokenizer.json path (for repr + pickle)
    is_byte_level: bool,      // true ByteLevel (not byte_fallback) — offsets supported
    // True when `is_byte_level && singleton_eow.is_none()`, all 256 byte singletons
    // decode to length 1, and every merge `(a, b) -> tg` satisfies
    // `len(tg) == len(a) + len(b)`. Guarantees every token's byte span in
    // `encode_with_offsets` is an exact contiguous prefix sum of `byte_span[t].1`,
    // unlocking the 10 GB/s SIMD+SharedTable+parallel encoder (and non-monotonic
    // ByteLevel models like Qwen3.6, Llama-4, gpt-oss-20b!).
    byte_len_exact: bool,
    // True when every token is produced before it is consumed (`produce_max <
    // consume_min`) — i.e. the merge ranks are monotonic, which guarantees the fast
    // batch `merge` and streaming merger equal canonical BPE. False for vocabularies
    // with rank inversions (e.g. gemma's whitespace-run tokens), which route to the
    // canonical merger. Every normal trained BPE is monotonic; see bpe::merge.
    monotonic: bool,
    // Special-token splitter for the AutoTokenizer path: a leftmost-longest matcher
    // over the added-token surfaces, so `encode_special` tokenizes a whole chat
    // string (specials + gaps) in one Rust pass instead of Python regex + a call
    // per fragment. Set once via `set_special_tokens`; None until then.
    special_ac: Option<aho_corasick::AhoCorasick>,
    special_prefilter: SpecialPrefilter,
    special_ids: Vec<u32>,     // pattern i -> token id
    special_lstrip: Vec<bool>, // absorb whitespace to the left of the match
    special_rstrip: Vec<bool>, // absorb whitespace to the right
    special_max_len: usize,    // max byte length among registered special tokens
    special_cut: bool,         // a `block_cut` could be inside of a special token
    special_skip_mask: Vec<bool>, // token id -> true iff `special == true` in added_tokens
    whisper_ts_begin: u32,     // `<|0.00|>` token id for Whisper models, else u32::MAX
    whisper_sop_id: u32,       // `<|startofprev|>` token id for Whisper prompt stripping
    whisper_sot_id: u32,       // `<|startoftranscript|>` token id for Whisper prompt stripping
    prepend_scheme: u8,        // 0 none, 1 always, 2 first, 3 never (metaspace prepend)
    // Load-time verified whole-chunk table (≤15-byte pre-token -> its single
    // token). See chunk_table.rs. Only consulted under Merge::Auto.
    chunk_table: chunk_table::ChunkTable,
    uid: u64,
    // Grow-only table of learned multi-token chunk encodings, shared by all
    // threads (see chunk_table::SharedTable). Memory-capped.
    learned: chunk_table::SharedTable,
    // Lock-free lazy shared table for 16..=31 byte chunks (99.8% of >15B words).
    long_table: chunk_table::SharedLongTable,
    // Learned encodings too long for `learned`/`long_table` (> 31B or > 11 toks),
    // shared by all threads, behind the per-thread caches.
    spill: chunk_table::SpillMap,
    // Which long chunks the cut path encoded are stored (on second sighting).
    door: chunk_table::Doorkeeper,
    // Pre-built Python ints for every token id (lazily, under the GIL), so a
    // result list is filled with INCREF'd pointers instead of allocating a fresh
    // PyLong per token — the dominant cost of returning list[int].
    int_table: OnceLock<Ints>,
    // Lazily built 16-byte inline decode table (zero startup cost if unused).
    decode_table: OnceLock<Vec<DecodeEntry>>,
    wide_decode: OnceLock<WideDecode>,
    /// tokens of non-Latin rows decoded without it
    wide_toks: std::sync::atomic::AtomicUsize,
    // Compact metadata for AutoTokenizer so Python skips re-parsing tokenizer.json.
    auto_meta: AutoMeta,
}

/// Fast SIMD prefilter for `encode_special_into`: before invoking the Aho-Corasick
/// automaton (which may hold 1,600+ patterns, e.g. Whisper's `<|0.00|>`..`<|30.00|>`),
/// scan for a shared 2-byte prefix or 1..=3 possible first bytes using `memchr`.
/// On plain text with no special tokens, this bypasses AC completely and runs the
/// SIMD BPE fast path directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecialPrefilter {
    None,
    Prefix2(u8, u8),
    /// All patterns are `>= 2` bytes and share a common first byte `b0`, while
    /// the second byte must have its bit set in `b1_mask` (e.g. Qwen2.5 `<`
    /// followed only by `/`, `t`, `|`, bypassing `x < 5` without AC).
    Prefix1Mask(u8, [u64; 4]),
    Bytes1(u8),
    Bytes2(u8, u8),
    Bytes3(u8, u8, u8),
    /// Exact SIMD nibble-table set prefilter for 4..=8 distinct first bytes
    /// (e.g. Gemma-2/3's `{'\t', '\n', '<', '[', 0xe2}`).
    /// `lo[b & 0xf] & hi[b >> 4]` has bit `i` set iff `b == b_i` (zero false
    /// positives for <= 8 bytes). `req_b1[i]` holds `0x100` (any next byte) or
    /// the single required second byte `c` when all patterns starting with `b_i`
    /// share `b[1] == c` (e.g. Gemma's `0xe2` -> `0x96`, skipping `—`/`’`/`“`!).
    SimdSet {
        lo: [u8; 16],
        hi: [u8; 16],
        req_b1: [u16; 8],
    },
}

#[inline(always)]
fn simd_set_confirm(hay: &[u8], idx: usize, m: u8, req_b1: &[u16; 8]) -> bool {
    let r = req_b1[m.trailing_zeros() as usize];
    r == 0x100 || (idx + 1 < hay.len() && hay[idx + 1] as u16 == r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_simd_set_avx2(
    hay: &[u8],
    lo: &[u8; 16],
    hi: &[u8; 16],
    req_b1: &[u16; 8],
) -> Option<usize> {
    use std::arch::x86_64::*;
    let lo_v = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo.as_ptr() as *const __m128i));
    let hi_v = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi.as_ptr() as *const __m128i));
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let n = hay.len();
    let ptr = hay.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let lo_n = _mm256_and_si256(v, mask_0f);
        let hi_n = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        let hit = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_v, lo_n),
            _mm256_shuffle_epi8(hi_v, hi_n),
        );
        let nz = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(hit, zero)) as u32);
        if nz != 0 {
            let mut bits = nz;
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                let b = *ptr.add(i + k);
                let m = lo[(b & 0x0f) as usize] & hi[(b >> 4) as usize];
                if simd_set_confirm(hay, i + k, m, req_b1) {
                    return Some(i + k);
                }
                bits &= bits - 1;
            }
        }
        i += 32;
    }
    while i < n {
        let b = *ptr.add(i);
        let m = lo[(b & 0x0f) as usize] & hi[(b >> 4) as usize];
        if m != 0 && simd_set_confirm(hay, i, m, req_b1) {
            return Some(i);
        }
        i += 1;
    }
    None
}

impl SpecialPrefilter {
    fn from_patterns(patterns: &[String]) -> Self {
        let mut first_bytes = [0u8; 8];
        let mut req_b1 = [0xFFFFu16; 8];
        let mut n_first = 0usize;
        let mut overflow = false;
        let mut common2: Option<(u8, u8)> = None;
        let mut all_ge2 = true;
        let mut same2 = true;
        let mut b1_mask = [0u64; 4];
        for p in patterns {
            let b = p.as_bytes();
            if b.is_empty() {
                return Self::None;
            }
            if b.len() < 2 {
                all_ge2 = false;
            } else {
                let b1 = b[1] as usize;
                b1_mask[b1 >> 6] |= 1u64 << (b1 & 63);
                if same2 {
                    match common2 {
                        None => common2 = Some((b[0], b[1])),
                        Some(pair) if pair != (b[0], b[1]) => same2 = false,
                        _ => {}
                    }
                }
            }
            let b0 = b[0];
            let slot = if let Some(pos) = first_bytes[..n_first].iter().position(|&x| x == b0) {
                pos
            } else if n_first < 8 {
                let pos = n_first;
                first_bytes[pos] = b0;
                n_first += 1;
                pos
            } else {
                overflow = true;
                8
            };
            if slot < 8 {
                if b.len() < 2 {
                    req_b1[slot] = 0x100;
                } else if req_b1[slot] == 0xFFFF {
                    req_b1[slot] = b[1] as u16;
                } else if req_b1[slot] != b[1] as u16 {
                    req_b1[slot] = 0x100;
                }
            }
        }
        if let Some((b0, b1)) = common2 {
            if all_ge2 && same2 {
                return Self::Prefix2(b0, b1);
            }
        }
        if !overflow && n_first == 1 && all_ge2 {
            return Self::Prefix1Mask(first_bytes[0], b1_mask);
        }
        if overflow {
            return Self::None;
        }
        match n_first {
            1 => Self::Bytes1(first_bytes[0]),
            2 => Self::Bytes2(first_bytes[0], first_bytes[1]),
            3 => Self::Bytes3(first_bytes[0], first_bytes[1], first_bytes[2]),
            4..=8 => {
                let mut lo = [0u8; 16];
                let mut hi = [0u8; 16];
                for (slot, &b0) in first_bytes[..n_first].iter().enumerate() {
                    let bit = 1u8 << slot;
                    lo[(b0 & 0x0f) as usize] |= bit;
                    hi[(b0 >> 4) as usize] |= bit;
                }
                Self::SimdSet { lo, hi, req_b1 }
            }
            _ => Self::None,
        }
    }

    #[inline]
    fn find_first(self, hay: &[u8]) -> Option<usize> {
        match self {
            Self::None => Some(0),
            Self::Prefix2(b0, b1) => {
                if hay.len() < 2 {
                    return None;
                }
                let mut pos = 0usize;
                let limit = hay.len() - 1;
                while pos < limit {
                    let off = memchr::memchr(b0, &hay[pos..limit])?;
                    let idx = pos + off;
                    if hay[idx + 1] == b1 {
                        return Some(idx);
                    }
                    pos = idx + 1;
                }
                None
            }
            Self::Prefix1Mask(b0, mask) => {
                if hay.len() < 2 {
                    return None;
                }
                let mut pos = 0usize;
                let limit = hay.len() - 1;
                while pos < limit {
                    let off = memchr::memchr(b0, &hay[pos..limit])?;
                    let idx = pos + off;
                    let b1 = hay[idx + 1] as usize;
                    if (mask[b1 >> 6] >> (b1 & 63)) & 1 != 0 {
                        return Some(idx);
                    }
                    pos = idx + 1;
                }
                None
            }
            Self::Bytes1(b0) => memchr::memchr(b0, hay),
            Self::Bytes2(b0, b1) => memchr::memchr2(b0, b1, hay),
            Self::Bytes3(b0, b1, b2) => memchr::memchr3(b0, b1, b2, hay),
            Self::SimdSet { lo, hi, req_b1 } => {
                let n = hay.len();
                let mut i = 0usize;
                #[cfg(target_arch = "aarch64")]
                if n >= 16 {
                    use std::arch::aarch64::*;
                    unsafe {
                        let lo_v = vld1q_u8(lo.as_ptr());
                        let hi_v = vld1q_u8(hi.as_ptr());
                        let mask_0f = vdupq_n_u8(0x0f);
                        let ptr = hay.as_ptr();
                        while i + 16 <= n {
                            let v = vld1q_u8(ptr.add(i));
                            let hit = vandq_u8(
                                vqtbl1q_u8(lo_v, vandq_u8(v, mask_0f)),
                                vqtbl1q_u8(hi_v, vshrq_n_u8::<4>(v)),
                            );
                            if vmaxvq_u8(hit) != 0 {
                                let mut buf = [0u8; 16];
                                vst1q_u8(buf.as_mut_ptr(), hit);
                                for (k, &m) in buf.iter().enumerate() {
                                    if m != 0 && simd_set_confirm(hay, i + k, m, &req_b1) {
                                        return Some(i + k);
                                    }
                                }
                            }
                            i += 16;
                        }
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
                    return unsafe { find_simd_set_avx2(hay, &lo, &hi, &req_b1) };
                }
                while i < n {
                    let b = hay[i];
                    let m = lo[(b & 0x0f) as usize] & hi[(b >> 4) as usize];
                    if m != 0 && simd_set_confirm(hay, i, m, &req_b1) {
                        return Some(i);
                    }
                    i += 1;
                }
                None
            }
        }
    }
}

/// Compact 24-byte pipeline record (down from 40B; chunk byte spans are
/// reconstructed from `ends[]` only on the <1% cold miss path).
#[derive(Clone, Copy)]
#[repr(C)]
struct PipeRec {
    lo: u64,
    hi: u64,
    p: u64,
}

#[derive(Default)]
struct Scratch {
    out: Vec<u32>,
    // buffers for the results of parallel tasks (`run_decoupled_tasks`)
    task_out: Vec<Vec<u32>>,
    task_counts: Vec<usize>,
    // UCS2 text of a decoded row
    units: Vec<u16>,
    // state of the vector pipeline (`engine.rs`), and the tokens of the chunks
    // it leaves to the scalar path
    #[cfg(target_arch = "x86_64")]
    engine: Option<Box<engine::Engine>>,
    #[cfg(target_arch = "x86_64")]
    side: Vec<u32>,
    chunk: Vec<u32>,
    // reusable scratch for the canonical merger (non-monotonic vocabularies).
    canon: bpe::CanonScratch,
    // scan-and-merge buffers: cached pair ranks (+ ping-pong), next tokens, src
    ranks: Vec<u32>,
    ntok: Vec<u32>,
    src: Vec<i32>,
    nrank: Vec<u32>,
    state: Vec<u32>,
    todo: Vec<(u32, u32)>,
    // per-thread memo of multi-token chunks (see chunk_table::DynCache)
    dyn_cache: chunk_table::DynCache,
    // per-thread exact memo of chunks longer than the table key (see LongCache)
    long_cache: chunk_table::LongCache,
    // reusable L1/L2 buffer for streaming WideStr -> UTF-8 transcoding
    utf8: Vec<u8>,
    // reusable ping-pong arenas for PretokPipe & DeepSeek CJK chunkers
    pipe: pretok_pipe::PipeScratch,
    cjk_cur: Vec<(usize, usize)>,
    cjk_nxt: Vec<(usize, usize)>,
    // non-ASCII BPE misses seen before the character-fold table is built
    fold_seen: u32,
    // ASCII BPE misses before the fold table exists (see `fold_table`)
    fold_ascii: u32,
    // long runs of 3-byte characters seen before the cut filter is built
    cut_seen: u32,
    /// Windows with kana or ideographs seen before `Tokenizer::pair_cuts` was built.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    cut_windows: u32,
    // `emit_cut3`: piece ends (relative to the chunk) and the multi-character
    // pieces' (lo, hi, learned slot address)
    cuts: Vec<u32>,
    piece_keys: Vec<(u64, u64, u64)>,
    // running share of tested positions that were NOT cuts (x256; 0 at
    // start, so new text gets tried) and a re-probe counter
    cut_miss: u16,
    cut_probe: u32,
}

impl Scratch {
    /// Two buffers of up to 1 MiB stay with the thread.
    fn keep_task_out(&mut self, mut bufs: Vec<Vec<u32>>) {
        bufs.append(&mut self.task_out);
        bufs.retain(|v| v.capacity() != 0 && v.capacity() <= 1 << 18);
        bufs.truncate(2);
        self.task_out = bufs;
    }

    /// Do not hold on to the buffers of an unusually long row.
    fn trim_decode_buffers(&mut self) {
        if self.out.capacity() > 1 << 18 {
            self.out = Vec::new();
        }
        if self.utf8.capacity() > 1 << 21 {
            self.utf8 = Vec::new();
        }
        if self.units.capacity() > 1 << 20 {
            self.units = Vec::new();
        }
    }
}

thread_local! {
    /// One reusable Scratch per OS thread: no per-call allocation of the merge
    /// buffers, and the DynCache stays warm across calls on the same thread.
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

/// A batch input item: a Python `str`, or `bytes` holding UTF-8 text. `bytes`
/// and ASCII `str` are borrowed without a copy, so a multi-GB `bytes` read
/// straight from a file costs nothing to pass in. A non-ASCII `str` is kept as
/// its raw code units (`Wide`) and converted to UTF-8 by `transcode_wide`, in
/// parallel with the GIL released.
enum TextArg {
    Str(PyText),
    Bytes(pyo3::pybacked::PyBackedBytes),
}

/// One text where a batch call wants a list of them. PyO3 would say "Can't
/// extract `str` to `Vec`"; this says what to do.
fn no_single_text(texts: &Bound<'_, PyAny>) -> PyResult<()> {
    use pyo3::types::PyByteArray;
    if texts.is_instance_of::<PyString>() || texts.is_instance_of::<PyBytes>() || texts.is_instance_of::<PyByteArray>() {
        let kind = texts.get_type().name()?;
        return Err(pyo3::exceptions::PyTypeError::new_err(format!("expected a list of texts, not a single {kind}: pass [text]")));
    }
    Ok(())
}

// Hand-written instead of `#[derive(FromPyObject)]`: the derive tries `str`
// first and, for a `bytes` item, builds (and drops) a Python exception before
// trying `bytes` — ~0.5 us per item, i.e. 200 ms on a 400k-document batch.
// A type check picks the right variant directly.
impl<'a, 'py> FromPyObject<'a, 'py> for TextArg {
    type Error = PyErr;
    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if obj.is_instance_of::<pyo3::types::PyBytes>() || obj.is_instance_of::<pyo3::types::PyByteArray>() {
            Ok(TextArg::Bytes(obj.extract().map_err(Into::<PyErr>::into)?))
        } else {
            Ok(TextArg::Str(obj.extract()?))
        }
    }
}

/// A `str` batch item. CPython stores a non-ASCII `str` as fixed-width code
/// units (1, 2 or 4 bytes each) and builds its UTF-8 form only on request —
/// on the calling thread, under the GIL, caching a copy on the object. For a
/// batch of non-ASCII documents that serial conversion cost more than the
/// whole parallel encode (1 GB of OpenWebText: 1.9 GB/s on the first call vs
/// 7 GB/s once Python had cached the UTF-8). So such strings are kept as their
/// code units and converted by `transcode_wide` on all cores instead.
/// ASCII strings, and strings whose UTF-8 Python already cached, are
/// borrowed as UTF-8 directly.
enum PyText {
    Utf8(PyBackedStr),
    Wide(WideStr),
}

/// In every BlockScan grammar a chunk that has a letter in it ends with the
/// last letter (and mark) of a run: none has a pattern with a space or
/// punctuation behind a letter. So a chunk starts between `left` and `right` if
/// these are a letter of any script and a space, or one of the punctuation
/// characters that Chinese and Japanese have in the place of a space. The next
/// word may begin with that character, so it goes to the right. `next` is the
/// character behind a space: only a single one counts, before a letter.
#[inline]
fn letter_boundary(left: u32, right: u32, next: impl FnOnce() -> Option<u32>) -> bool {
    let end = match right {
        0x20 => next().is_some_and(unicode::is_letter),
        _ => matches!(right, 0x3001 | 0x3002 | 0xff01 | 0xff0c | 0xff1f),
    };
    end && unicode::is_letter(left)
}

/// A [`letter_boundary`] in UTF-8, not far behind `target`. The characters at a
/// cut are complete, also in input that was not checked yet. Without `punct`
/// only spaces count: normalization changes the wide punctuation, but nothing
/// ever joins with a space before it.
fn letter_cut(b: &[u8], target: usize, lim: usize, punct: bool) -> Option<usize> {
    let after = |p: usize| {
        let part = &b[p..b.len().min(p + 4)];
        let good = std::str::from_utf8(part).map_or_else(|e| e.valid_up_to(), str::len);
        std::str::from_utf8(&part[..good]).ok()?.chars().next().map(u32::from)
    };
    let before = |p: usize| {
        let lead = (p.saturating_sub(4)..p).rev().find(|&i| b[i] & 0xc0 != 0x80)?;
        std::str::from_utf8(&b[lead..p]).ok()?.chars().next().map(u32::from)
    };
    let end = lim.min(target + 256).min(b.len().saturating_sub(2));
    (target.max(1)..end).find(|&p| {
        let right = match b[p] {
            b' ' => Some(0x20),
            0xe3 | 0xef if punct => after(p),
            _ => None,
        };
        right.is_some_and(|r| before(p).is_some_and(|l| letter_boundary(l, r, || after(p + 1))))
    })
}

/// Additional cuts for BlockScan's Word, Generic and CamelCase grammars.
/// After an ASCII letter or digit a comma, colon or double quote starts a
/// new chunk (unlike the apostrophe in contractions). A single space between
/// an ASCII lowercase letter and a letter starts the next word. A digit
/// cannot be a prefix of a word in any of the three grammars. Ending
/// its number run at an ASCII letter preserves the digit-group phase.
/// For deferred normalization keep an ASCII guard after the first
/// character of the next word as well.
/// Bound the scalar search so unsplittable input keeps the fast newline scan.
#[inline]
fn block_cut<T: Copy + Into<u32>>(u: &[T], target: usize, lim: usize) -> Option<usize> {
    let end = lim.min(target + 256).min(u.len().saturating_sub(2));
    for i in target..end {
        let cur = u[i].into();
        // Fixed-width Python code units (u16 or u32): each is a character.
        if std::mem::size_of::<T>() > 1 && letter_boundary(u[i - 1].into(), cur, || Some(u[i + 1].into())) {
            return Some(i);
        }
        if cur < 128 && (cur as u8).is_ascii_alphabetic() {
            let prev = u[i - 1].into();
            if prev < 128 && (prev as u8).is_ascii_digit() && u[i + 1].into() < 128 {
                return Some(i);
            }
            continue;
        }
        if cur >= 128 || !matches!(cur as u8, b' ' | b'"' | b',' | b':') {
            continue;
        }
        let prev = u[i - 1].into();
        if prev >= 128 || u[i + 1].into() >= 128 {
            continue;
        }
        if cur as u8 == b' ' {
            if (prev as u8).is_ascii_lowercase()
                && (u[i + 1].into() as u8).is_ascii_alphabetic()
                && u[i + 2].into() < 128
            {
                return Some(i);
            }
        } else if (prev as u8).is_ascii_alphanumeric() {
            return Some(i);
        }
    }
    None
}

/// The code units of a non-ASCII `str`; `_obj` keeps the (immutable) string
/// and therefore `data` alive.
struct WideStr {
    _obj: Py<PyAny>,
    kind: u8,
    data: *const u8,
    len: usize,
}
// SAFETY: `data` points into an immutable Python str owned by `_obj`; CPython
// never modifies the code units of a str that has other references, so it is
// read-only memory for as long as this value lives.
unsafe impl Send for WideStr {}
unsafe impl Sync for WideStr {}

impl WideStr {
    /// `obj` if it is a non-ASCII `str` without a UTF-8 copy.
    #[inline]
    fn of(obj: pyo3::Borrowed<'_, '_, PyAny>) -> Option<Self> {
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
        // SAFETY: CPython-layout accessors on an object checked to be a str.
        unsafe {
            use pyo3::ffi;
            let p = obj.as_ptr();
            if ffi::PyUnicode_Check(p) != 0 {
                #[cfg(not(Py_3_12))]
                let ready = ffi::PyUnicode_READY(p) == 0;
                #[cfg(Py_3_12)]
                let ready = true;
                if ready {
                    let data = ffi::PyUnicode_DATA(p) as *const u8;
                    #[cfg(not(Py_3_14))]
                    let compact_non_ascii =
                        ffi::PyUnicode_IS_COMPACT(p) != 0 && ffi::PyUnicode_IS_ASCII(p) == 0;
                    #[cfg(Py_3_14)]
                    let compact_non_ascii = (data as usize).wrapping_sub(p as usize)
                        == std::mem::size_of::<ffi::PyCompactUnicodeObject>();
                    if compact_non_ascii
                        && (*(p as *mut ffi::PyCompactUnicodeObject)).utf8.is_null()
                    {
                        return Some(WideStr {
                            _obj: obj.to_owned().unbind(),
                            kind: ffi::PyUnicode_KIND(p) as u8,
                            data,
                            len: ffi::PyUnicode_GET_LENGTH(p) as usize,
                        });
                    }
                }
            }
        }
        #[cfg(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))]
        let _ = obj;
        None
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for PyText {
    type Error = PyErr;
    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        match WideStr::of(obj) {
            Some(w) => Ok(PyText::Wide(w)),
            None => Ok(PyText::Utf8(obj.extract()?)),
        }
    }
}

/// The text of a single call as UTF-8. For a non-ASCII `str` CPython makes it
/// one character at a time, which takes longer than half of an encode, and
/// keeps the copy in the object. Here vector code writes it to a buffer that
/// the thread uses again for the next call.
enum Text<'a> {
    Held(&'a str),
    Own(Vec<u8>),
    /// from `spare`
    Long(Vec<u8>),
}

thread_local! {
    static TEXT_BUF: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}

/// The text of `obj` if it is an ASCII `str`.
#[inline]
fn ascii_text<'a>(obj: pyo3::Borrowed<'a, '_, PyAny>) -> Option<&'a str> {
    #[cfg(all(Py_3_12, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
    // SAFETY: CPython-layout accessors on an object checked to be a `str`, which
    // does not change and lives as long as `'a`. Its text follows the short
    // header only if it is ASCII.
    unsafe {
        use pyo3::ffi;
        let p = obj.as_ptr();
        if ffi::PyUnicode_CheckExact(p) != 0 {
            let data = ffi::PyUnicode_DATA(p) as *const u8;
            if (data as usize).wrapping_sub(p as usize) == std::mem::size_of::<ffi::PyASCIIObject>() {
                return Some(std::str::from_utf8_unchecked(std::slice::from_raw_parts(data, ffi::PyUnicode_GET_LENGTH(p) as usize)));
            }
        }
    }
    let _ = obj;
    None
}

impl<'a, 'py> FromPyObject<'a, 'py> for Text<'a> {
    type Error = PyErr;
    #[inline]
    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Some(text) = ascii_text(obj) {
            return Ok(Text::Held(text));
        }
        if let Some(wide) = WideStr::of(obj) {
            if let Some(buf) = wide.long_utf8() {
                return Ok(Text::Long(buf));
            }
            let mut text = Text::Own(TEXT_BUF.take());
            if let Text::Own(buf) = &mut text {
                buf.clear();
                if wide.append_utf8(0, wide.len, buf).is_ok() {
                    return Ok(text);
                }
            }
            // a lone surrogate: CPython has the exception for it
        }
        Ok(Text::Held(obj.extract()?))
    }
}

impl std::ops::Deref for Text<'_> {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        match self {
            Text::Held(t) => t,
            // SAFETY: written by `append_utf8` or `long_utf8`
            Text::Own(buf) | Text::Long(buf) => unsafe { std::str::from_utf8_unchecked(buf) },
        }
    }
}

impl Drop for Text<'_> {
    fn drop(&mut self) {
        match self {
            Text::Own(buf) if buf.capacity() <= 1 << 20 => {
                let _ = TEXT_BUF.try_with(|b| b.set(std::mem::take(buf)));
            }
            Text::Long(buf) => spare::keep(std::mem::take(buf)),
            _ => {}
        }
    }
}

impl PyText {
    fn wide(&self) -> Option<&WideStr> {
        match self {
            PyText::Wide(w) => Some(w),
            PyText::Utf8(_) => None,
        }
    }
}

impl WideStr {
    /// Exact UTF-8 length of code units [lo, hi).
    fn utf8_len(&self, lo: usize, hi: usize) -> usize {
        // SAFETY: `data` holds `len` units of `kind` bytes each (see WideStr).
        unsafe {
            match self.kind {
                1 => utf8_len(&std::slice::from_raw_parts(self.data, self.len)[lo..hi]),
                2 => utf8_len(&std::slice::from_raw_parts(self.data as *const u16, self.len)[lo..hi]),
                _ => utf8_len(&std::slice::from_raw_parts(self.data as *const u32, self.len)[lo..hi]),
            }
        }
    }

    /// Write the UTF-8 of code units [lo, hi) to `dst`; Err(position) on a surrogate.
    /// SAFETY: `dst` valid for `self.utf8_len(lo, hi)` writes.
    unsafe fn write_utf8(&self, lo: usize, hi: usize, dst: *mut u8) -> Result<usize, usize> {
        match self.kind {
            1 => units_to_utf8(&std::slice::from_raw_parts(self.data, self.len)[lo..hi], dst),
            2 => ucs2_to_utf8_ptr(&std::slice::from_raw_parts(self.data as *const u16, self.len)[lo..hi], dst),
            _ => ucs4_to_utf8_ptr(&std::slice::from_raw_parts(self.data as *const u32, self.len)[lo..hi], dst),
        }
        .map_err(|i| lo + i)
    }

    /// Stream-append UTF-8 of code units `[lo, hi)` into a reusable `Vec<u8>`.
    /// Never calls Python's allocator or mutates the `str` object.
    fn append_utf8(&self, lo: usize, hi: usize, dst: &mut Vec<u8>) -> Result<(), usize> {
        let count = hi - lo;
        if count == 0 {
            return Ok(());
        }
        unsafe {
            match self.kind {
                1 => {
                    let sl = &std::slice::from_raw_parts(self.data, self.len)[lo..hi];
                    latin1_to_utf8_append(sl, dst);
                    Ok(())
                }
                2 => {
                    let sl = &std::slice::from_raw_parts(self.data as *const u16, self.len)[lo..hi];
                    ucs2_to_utf8_append(sl, dst).map_err(|i| lo + i)
                }
                _ => {
                    let sl = &std::slice::from_raw_parts(self.data as *const u32, self.len)[lo..hi];
                    ucs4_to_utf8_append(sl, dst).map_err(|i| lo + i)
                }
            }
        }
    }

    /// The UTF-8 of a string that is long enough to be encoded by several threads,
    /// in memory from `spare`. `None` for a shorter one, or if there is a lone
    /// surrogate.
    ///
    /// The threads that encoded the last text still have this memory in their
    /// caches, and a CPU with several L3 caches needs 20 ns to get one line of it
    /// back. So this thread makes the text in small parts and copies them past
    /// the caches. (It does not call the others: they would do the same to the
    /// memory of the string, which Python uses again for the next objects.)
    fn long_utf8(&self) -> Option<Vec<u8>> {
        if self.len < SPLIT_MIN / 4 {
            return None;
        }
        // most strings of this length are too short: a few characters show it
        const SOME: usize = 64;
        let some: usize = (0..SOME).map(|k| k * (self.len / SOME)).map(|i| self.utf8_len(i, i + 1)).sum();
        if self.len / SOME * some < SPLIT_MIN / 8 * 7 {
            return None;
        }
        let total = self.utf8_len(0, self.len);
        if total < SPLIT_MIN {
            return None;
        }
        let mut out: Vec<u8> = spare::vec(total).0;
        #[cfg(not(target_arch = "x86_64"))]
        // SAFETY: there is room for `total` bytes
        let len = unsafe { self.write_utf8(0, self.len, out.as_mut_ptr()) }.ok()?;
        #[cfg(target_arch = "x86_64")]
        let len = {
            const PART: usize = 1 << 13;
            let (mut len, mut part) = (0, Vec::with_capacity(4 * PART));
            for lo in (0..self.len).step_by(PART) {
                let hi = (lo + PART).min(self.len);
                self.append_utf8(lo, hi, &mut part).ok()?;
                // whole cache lines; the rest goes with the next part
                let n = if hi < self.len { part.len() & !63 } else { part.len() };
                // SAFETY: `total` bytes in all
                unsafe { utf8_simd::copy_past_caches(&part[..n], out.as_mut_ptr().add(len)) };
                len += n;
                part.drain(..n);
            }
            len
        };
        assert_eq!(len, total);
        // SAFETY: written just now
        unsafe { out.set_len(len) };
        Some(out)
    }

    /// Exact BlockScan chunk boundaries in native code units. Only used
    /// for the identity-normalized, streaming BlockScan path.
    fn split_points(&self, seg: usize) -> Vec<usize> {
        fn find<T: Copy + Into<u32>>(u: &[T], seg: usize) -> Vec<usize> {
            let n = u.len();
            let mut pts = vec![0usize];
            let mut target = seg;
            while target < n {
                let lim = (target + seg).min(n);
                let mut found = block_cut(u, target.max(1), lim);
                let mut i = target.max(1);
                while found.is_none() && i < lim {
                    let prev: u32 = u[i - 1].into();
                    let cur: u32 = u[i].into();
                    if prev == b'\n' as u32 && cur < 128 && (cur as u8).is_ascii_alphabetic() {
                        found = Some(i);
                        break;
                    }
                    i += 1;
                }
                match found {
                    Some(p) => {
                        pts.push(p);
                        target = p + seg;
                    }
                    None => target = lim + 1,
                }
            }
            pts.push(n);
            pts
        }
        unsafe {
            match self.kind {
                1 => find(std::slice::from_raw_parts(self.data, self.len), seg),
                2 => find(std::slice::from_raw_parts(self.data as *const u16, self.len), seg),
                _ => find(std::slice::from_raw_parts(self.data as *const u32, self.len), seg),
            }
        }
    }
}

/// UTF-8 views of the wide strs of a batch (in order). They point into each
/// str's own UTF-8 cache, so they live as long as the batch's items.
#[derive(Default)]
struct WideCopies {
    spans: Vec<(usize, usize)>,
}
// SAFETY: read-only views of immutable UTF-8 kept alive by the batch items.
unsafe impl Send for WideCopies {}
unsafe impl Sync for WideCopies {}

impl WideCopies {
    fn get(&self, k: usize) -> &str {
        let (p, n) = self.spans[k];
        // SAFETY: (p, n) is a str's cached UTF-8 (written by units_to_utf8 or
        // by CPython), alive while the batch items are.
        unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(p as *const u8, n)) }
    }
    /// `&str` of each wide item in order.
    fn iter(&self) -> impl Iterator<Item = &str> {
        (0..self.spans.len()).map(move |k| self.get(k))
    }
}

/// Give every wide str among `items` its UTF-8 form, exactly as CPython's
/// `PyUnicode_AsUTF8AndSize` would — the bytes go into the str's own UTF-8
/// cache, allocated with Python's allocator on this (GIL-holding) thread — but
/// with the conversion itself done on all cores. Afterwards the strings are
/// in the same state as after the serial CPython conversion (so a later call
/// borrows them for free). Small batches use CPython's conversion directly.
/// A string with a lone surrogate raises Python's own UnicodeEncodeError.
fn transcode_wide<'a>(py: Python<'_>, items: impl Iterator<Item = Option<&'a WideStr>>, num_threads: usize) -> PyResult<WideCopies> {
    use pyo3::ffi;
    const BIG: usize = 4 << 20;
    const PIECE: usize = 1 << 20;
    let all: Vec<&WideStr> = items.flatten().collect();
    if all.is_empty() {
        return Ok(WideCopies::default());
    }
    let total: usize = all.iter().map(|w| w.len).sum();
    let par = num_threads != 1 && total >= 1 << 16 && parallel_ok();
    let cpython = |w: &WideStr| -> PyResult<(usize, usize)> {
        let mut n: ffi::Py_ssize_t = 0;
        // SAFETY: a live str object; GIL held.
        let p = unsafe { ffi::PyUnicode_AsUTF8AndSize(w._obj.as_ptr(), &mut n) };
        if p.is_null() {
            Err(PyErr::fetch(py))
        } else {
            Ok((p as usize, n as usize))
        }
    };
    if !par {
        return Ok(WideCopies { spans: all.iter().map(|w| cpython(w)).collect::<PyResult<_>>()? });
    }
    // the same str object may appear many times: convert each object once
    let mut wides: Vec<&WideStr> = Vec::with_capacity(all.len());
    let mut uniq_of: Vec<u32> = Vec::with_capacity(all.len());
    {
        let mut idx: rustc_hash::FxHashMap<usize, u32> =
            rustc_hash::FxHashMap::with_capacity_and_hasher(all.len(), Default::default());
        for w in &all {
            let u = *idx.entry(w._obj.as_ptr() as usize).or_insert_with(|| {
                wides.push(w);
                (wides.len() - 1) as u32
            });
            uniq_of.push(u);
        }
    }
    // 1. exact UTF-8 length of each string (per 1M-unit piece for big ones)
    let lens: Vec<Vec<usize>> = in_pool(num_threads, || {
        wides
            .par_iter()
            .with_min_len(8)
            .map(|w| {
                if w.len >= BIG {
                    (0..w.len.div_ceil(PIECE)).into_par_iter().map(|p| w.utf8_len(p * PIECE, ((p + 1) * PIECE).min(w.len))).collect()
                } else {
                    vec![w.utf8_len(0, w.len)]
                }
            })
            .collect()
    });
    // 2. allocate each cache buffer with Python's allocator (CPython frees it
    //    with PyObject_Free when the str dies), on this thread
    let mut bufs: Vec<usize> = Vec::with_capacity(wides.len());
    for l in &lens {
        let n: usize = l.iter().sum();
        // SAFETY: GIL held.
        let p = unsafe { ffi::PyObject_Malloc(n + 1) } as usize;
        if p == 0 {
            for &q in &bufs {
                // SAFETY: allocated above, not published.
                unsafe { ffi::PyObject_Free(q as *mut std::ffi::c_void) };
            }
            return Err(pyo3::exceptions::PyMemoryError::new_err("out of memory converting str to UTF-8"));
        }
        bufs.push(p);
    }
    // 3. convert in parallel (workers only write the fresh buffers)
    let res = in_pool(num_threads, || -> Result<(), usize> {
        (0..wides.len()).into_par_iter().with_min_len(8).try_for_each(|k| {
            let w = wides[k];
            let dst = bufs[k] as *mut u8;
            let l = &lens[k];
            // SAFETY: piece p writes exactly l[p] bytes at its offset; the
            // buffer holds sum(l) + 1 bytes.
            unsafe {
                if l.len() == 1 {
                    w.write_utf8(0, w.len, dst).map_err(|_| k)?;
                } else {
                    let offs: Vec<usize> = l.iter().scan(0usize, |a, &x| { let o = *a; *a += x; Some(o) }).collect();
                    let d = dst as usize;
                    (0..l.len()).into_par_iter().try_for_each(|p| {
                        w.write_utf8(p * PIECE, ((p + 1) * PIECE).min(w.len), (d as *mut u8).add(offs[p])).map(|_| ())
                    }).map_err(|_| k)?;
                }
                *dst.add(l.iter().sum::<usize>()) = 0;
            }
            Ok(())
        })
    });
    if let Err(k) = res {
        for &q in &bufs {
            // SAFETY: allocated above, not published.
            unsafe { ffi::PyObject_Free(q as *mut std::ffi::c_void) };
        }
        // Python's own conversion raises the canonical error for this string
        return Err(match wides[k]._obj.bind(py).extract::<PyBackedStr>() {
            Err(e) => e,
            Ok(_) => PyValueError::new_err("str is not encodable as UTF-8"),
        });
    }
    // 4. publish into each str's UTF-8 cache, as PyUnicode_AsUTF8AndSize does
    let mut spans_u: Vec<(usize, usize)> = Vec::with_capacity(wides.len());
    for (k, w) in wides.iter().enumerate() {
        let n: usize = lens[k].iter().sum();
        // SAFETY: GIL held; a compact non-ASCII str whose cache was empty at
        // extraction (checked in PyText::extract) and still is: nothing ran
        // Python code since. If it was filled meanwhile, keep that one.
        unsafe {
            let c = w._obj.as_ptr() as *mut ffi::PyCompactUnicodeObject;
            if (*c).utf8.is_null() {
                (*c).utf8 = bufs[k] as *mut std::ffi::c_char;
                (*c).utf8_length = n as ffi::Py_ssize_t;
            } else {
                ffi::PyObject_Free(bufs[k] as *mut std::ffi::c_void);
            }
            spans_u.push(((*c).utf8 as usize, (*c).utf8_length as usize));
        }
    }
    Ok(WideCopies { spans: uniq_of.iter().map(|&u| spans_u[u as usize]).collect() })
}

/// Run `f` on the pool for `num_threads` (0 = the global pool).
fn in_pool<R: Send>(num_threads: usize, f: impl FnOnce() -> R + Send) -> R {
    match num_threads {
        n if n > 1 => match fixed_pool(n.min(1024)) {
            Some(pool) => pool.install(f),
            None => f(),
        },
        _ => f(),
    }
}

/// `transcode_wide` for `str` items (GIL held).
fn wide_texts(py: Python<'_>, texts: &[PyText], num_threads: usize) -> PyResult<WideCopies> {
    transcode_wide(py, texts.iter().map(PyText::wide), num_threads)
}

/// As `wide_texts`, for `str`-or-`bytes` items.
fn wide_args(py: Python<'_>, texts: &[TextArg], num_threads: usize) -> PyResult<WideCopies> {
    transcode_wide(py, texts.iter().map(TextArg::wide), num_threads)
}

/// `&str` views of `PyText` items: borrowed, or from `wide` (the
/// `transcode_wide` output for the same items, in order).
fn text_views<'a>(items: &'a [PyText], wide: &'a WideCopies) -> Vec<&'a str> {
    let mut w = wide.iter();
    items
        .iter()
        .map(|t| match t {
            PyText::Utf8(s) => &**s,
            PyText::Wide(_) => w.next().expect("one transcoded copy per wide item"),
        })
        .collect()
}

/// Borrow every item as `&str`. `bytes` items must be valid UTF-8 (the same
/// requirement a `str` has); large ones are validated in parallel, split at
/// character boundaries (a byte that is not 10xxxxxx starts a char).
/// A batch input: UTF-8 `&str`, unvalidated `bytes`, or a compact non-ASCII
/// Python `str` (`Wide`) transcoded on the fly in per-worker L1/L2 scratch.
#[derive(Clone, Copy)]
enum Src<'a> {
    Str(&'a str),
    Raw(&'a [u8]),
    Wide(&'a WideStr),
}

#[derive(Clone, Copy, Debug)]
enum BadInput {
    Bytes(usize),
    Wide(usize),
}

/// Element type of the batch engine's final output buffer. Workers always
/// encode into `u32` scratch (cache-resident); only the copy into the final
/// buffer narrows, so `u16` output halves the bytes written to fresh memory
/// (and its page faults).
trait OutTok: Copy + Send + Sync + 'static {
    /// Write `src` to `dst[..src.len()]`.
    /// SAFETY: `dst` valid for `src.len()` writes.
    unsafe fn put(src: &[u32], dst: *mut Self);
    /// Convert an owned `Vec<u32>` into `Vec<Self>` (zero-copy for `u32`).
    fn from_u32(src: Vec<u32>) -> Vec<Self>;
}
impl OutTok for u32 {
    #[inline]
    unsafe fn put(src: &[u32], dst: *mut u32) {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
    }
    #[inline]
    fn from_u32(src: Vec<u32>) -> Vec<u32> {
        src
    }
}
impl OutTok for u16 {
    #[inline]
    unsafe fn put(src: &[u32], dst: *mut u16) {
        // ids < vocab_size <= 65536 (checked by the caller); vectorizes to
        // narrowing moves
        let d = std::slice::from_raw_parts_mut(dst, src.len());
        for (x, &y) in d.iter_mut().zip(src) {
            *x = y as u16;
        }
    }
    #[inline]
    fn from_u32(src: Vec<u32>) -> Vec<u16> {
        let mut o = Vec::with_capacity(src.len());
        // SAFETY: capacity src.len(); every element written by put.
        unsafe {
            Self::put(&src, o.as_mut_ptr());
            o.set_len(src.len());
        }
        o
    }
}

/// Document ranges of `b` split on `sep` (non-empty): exactly `bytes.split`
/// (leftmost, non-overlapping matches; separators dropped; empty pieces kept).
/// Large inputs are searched in parallel pieces (SIMD substring search); all
/// occurrences are collected, then the leftmost non-overlapping ones kept.
fn split_on(b: &[u8], sep: &[u8], num_threads: usize) -> Vec<(usize, usize)> {
    let n = b.len();
    let k = sep.len();
    let finder = memchr::memmem::Finder::new(sep);
    let find_all = |lo: usize, hi: usize| -> Vec<usize> {
        // occurrences starting in [lo, hi), overlapping ones included
        let end = (hi + k - 1).min(n);
        let mut v = Vec::new();
        let mut p = lo;
        while p < hi {
            match finder.find(&b[p..end]) {
                Some(i) if p + i < hi => {
                    v.push(p + i);
                    p += i + 1;
                }
                _ => break,
            }
        }
        v
    };
    const PIECE: usize = 8 << 20;
    let occ: Vec<usize> = if n >= 2 * PIECE && num_threads != 1 && parallel_ok() {
        let cuts: Vec<usize> = (0..n.div_ceil(PIECE)).map(|i| i * PIECE).collect();
        cuts.par_iter().map(|&lo| find_all(lo, (lo + PIECE).min(n))).collect::<Vec<_>>().concat()
    } else {
        find_all(0, n)
    };
    let mut docs = Vec::with_capacity(occ.len() + 1);
    let mut start = 0usize;
    for o in occ {
        if o >= start {
            docs.push((start, o));
            start = o + k;
        }
    }
    docs.push((start, n));
    docs
}

/// Inputs for the batch engine. With `lazy` (models without a normalizer),
/// `bytes` items are NOT validated here: each worker validates the slice it
/// is about to encode, so the input is read once instead of twice (an
/// up-front pass over a 2 GB `bytes` was ~10% of a one-call encode).
/// `wide`: `transcode_wide` of the items' wide strs (see `TextArg::wide`).
fn texts_as_src<'a>(items: &'a [TextArg], wide: &'a WideCopies, lazy: bool) -> PyResult<Vec<Src<'a>>> {
    if lazy {
        let mut w = wide.iter();
        return Ok(items
            .iter()
            .map(|t| match t {
                TextArg::Str(PyText::Utf8(s)) => Src::Str(s),
                TextArg::Str(PyText::Wide(_)) => Src::Str(w.next().expect("one copy per wide item")),
                TextArg::Bytes(b) => Src::Raw(b),
            })
            .collect());
    }
    Ok(texts_as_str(items, wide)?.into_iter().map(Src::Str).collect())
}

/// Zero-allocation `Src` view for streaming `WideStr` transcoding (no GIL
/// `transcode_wide` pass, no `PyObject_Malloc`, no full-corpus UTF-8 copy).
fn texts_as_src_stream<'a>(items: &'a [TextArg]) -> Vec<Src<'a>> {
    items
        .iter()
        .map(|t| match t {
            TextArg::Str(PyText::Utf8(s)) => Src::Str(s),
            TextArg::Str(PyText::Wide(w)) => Src::Wide(w),
            TextArg::Bytes(b) => Src::Raw(b),
        })
        .collect()
}

/// Compact 24-byte owned handle to one Python `str` or `bytes` batch item.
/// Avoids PyO3's 48-byte `TextArg`, generic `PyIter_Next`, and per-item C-API
/// overhead on compact ASCII / cached UTF-8 `str` and `bytes` lists.
const FAST_TAG_SHIFT: u32 = 61;
/// not ASCII, but it looks as if most of it is (see [`FastItem::new`])
const FAST_LIGHT: usize = 1 << 60;
const FAST_LEN_MASK: usize = FAST_LIGHT - 1;
const FAST_ASCII: usize = 0; // compact PyASCIIObject — guaranteed pure ASCII
const FAST_UTF8: usize = 1;  // compact PyCompactUnicodeObject with cached UTF-8
const FAST_RAW: usize = 2;   // PyBytesObject (unvalidated UTF-8)
const FAST_WIDE1: usize = 3;
const FAST_WIDE2: usize = 4;
const FAST_WIDE4: usize = 5;

#[derive(Clone, Copy)]
struct FastItem {
    obj: *mut pyo3::ffi::PyObject,
    ptr: *const u8,
    len_tag: usize,
}
// SAFETY: `ptr` points into immutable Python `str`/`bytes` kept alive by `obj`
// whose refcount is owned by `FastBatch` on the calling thread while detached.
unsafe impl Send for FastItem {}
unsafe impl Sync for FastItem {}

impl FastItem {
    #[inline(always)]
    fn len(self) -> usize {
        self.len_tag & FAST_LEN_MASK
    }
    #[inline(always)]
    fn tag(self) -> usize {
        self.len_tag >> FAST_TAG_SHIFT
    }
    /// The text of `obj` in `len` units at `ptr`. With `look`, the first ones
    /// decide whether it is mostly ASCII: a single curly quote makes Python
    /// store all of an English text in 2 bytes per character.
    ///
    /// # Safety
    /// As the type says; `obj` is a new reference.
    #[cfg_attr(not(Py_3_12), allow(dead_code))]
    #[inline]
    unsafe fn new(obj: *mut pyo3::ffi::PyObject, ptr: *const u8, len: usize, tag: usize, look: bool) -> Self {
        unsafe fn light<T: Copy + Into<u32>>(p: *const T) -> bool {
            (0..32).map(|i| ((*p.add(i)).into() >= 0x80) as u32).sum::<u32>() <= 8
        }
        let light = look
            && len >= 32
            && match tag {
                FAST_UTF8 | FAST_RAW => light(ptr),
                FAST_WIDE2 => light(ptr as *const u16),
                FAST_WIDE4 => light(ptr as *const u32),
                _ => false,
            };
        FastItem { obj, ptr, len_tag: len | tag << FAST_TAG_SHIFT | if light { FAST_LIGHT } else { 0 } }
    }
    /// About how long it takes to encode the first `lim` units, in bytes of
    /// ASCII: a Chinese or Russian character is as much work as 3 to 5 of them.
    #[inline(always)]
    fn work(self, lim: usize) -> usize {
        let each = if self.len_tag & FAST_LIGHT != 0 { 1 } else { [1, 2, 2, 2, 4, 4, 4, 4][self.tag() & 7] };
        self.len().min(lim) * each
    }
    #[inline(always)]
    fn append_wide_utf8(self, dst: &mut Vec<u8>) -> Result<(), usize> {
        let count = self.len();
        if count == 0 {
            return Ok(());
        }
        unsafe {
            match self.tag() {
                FAST_WIDE1 => {
                    latin1_to_utf8_append(std::slice::from_raw_parts(self.ptr, count), dst);
                    Ok(())
                }
                FAST_WIDE2 => {
                    ucs2_to_utf8_append(std::slice::from_raw_parts(self.ptr as *const u16, count), dst)
                }
                _ => {
                    ucs4_to_utf8_append(std::slice::from_raw_parts(self.ptr as *const u32, count), dst)
                }
            }
        }
    }

    /// For the first `cap` tokens of a long wide text: how many units of it to
    /// convert, up to a place where a word always begins ([`block_cut`], or only
    /// spaces between letters). So the tokens of this part are the first ones of
    /// the text. `None` if that is most of it, or if the rest has a surrogate,
    /// which is an error even there.
    fn head(self, cap: usize, spaces: bool) -> Option<usize> {
        fn find<T: Copy + Into<u32>>(u: &[T], cap: usize, spaces: bool) -> Option<usize> {
            // a Chinese character is about one token, 4 to 6 other letters are one
            let dense = u.len() > 64 && u[..64].iter().filter(|&&c| c.into() >= 0x2E80).count() > 20;
            let target = cap.saturating_mul(if dense { 2 } else { 6 }).saturating_add(128);
            if u.len() < target.saturating_add(512) {
                return None;
            }
            let cut = if spaces {
                (target..target + 256).find(|&i| u[i].into() == 0x20 && letter_boundary(u[i - 1].into(), 0x20, || Some(u[i + 1].into())))
            } else {
                block_cut(u, target, u.len())
            }?;
            let bad = |part: &[T]| part.iter().fold(false, |bad, &c| bad | (c.into() & 0xFFFF_F800 == 0xD800));
            (std::mem::size_of::<T>() == 1 || !u[cut..].chunks(256).any(bad)).then_some(cut)
        }
        // SAFETY: as the type says
        unsafe {
            match self.tag() {
                FAST_WIDE1 => find(std::slice::from_raw_parts(self.ptr, self.len()), cap, spaces),
                FAST_WIDE2 => find(std::slice::from_raw_parts(self.ptr as *const u16, self.len()), cap, spaces),
                FAST_WIDE4 => find(std::slice::from_raw_parts(self.ptr as *const u32, self.len()), cap, spaces),
                _ => None,
            }
        }
    }

    /// Borrow this `FastItem` as `&str`, using `wide_buf` only for Python wide
    /// strings (`FAST_WIDE1/2/4`). Returns `Err(BadInput)` on invalid UTF-8 bytes
    /// or lone UTF-16 surrogates.
    #[inline(always)]
    fn as_str(self, idx: usize, wide_buf: &mut Vec<u8>) -> Result<&str, BadInput> {
        unsafe {
            match self.tag() {
                FAST_ASCII | FAST_UTF8 => Ok(std::str::from_utf8_unchecked(
                    std::slice::from_raw_parts(self.ptr, self.len()),
                )),
                FAST_RAW => {
                    let sl = std::slice::from_raw_parts(self.ptr, self.len());
                    simdutf8::basic::from_utf8(sl).map_err(|_| BadInput::Bytes(idx))
                }
                _ => {
                    wide_buf.clear();
                    self.append_wide_utf8(wide_buf).map_err(|_| BadInput::Wide(idx))?;
                    Ok(std::str::from_utf8_unchecked(wide_buf.as_slice()))
                }
            }
        }
    }
}

/// GIL-bound container of `FastItem`s; `Drop` safely decrefs every owned item
/// while the GIL token `_py` is still alive.
struct FastBatch<'py> {
    items: Vec<FastItem>,
    total_len: usize,
    /// see [`FastItem::work`]
    work: usize,
    max_len: usize,
    has_bytes: bool,
    _py: Python<'py>,
}

impl FastBatch<'_> {
    #[cfg_attr(not(Py_3_12), allow(dead_code))]
    #[inline(always)]
    fn push(&mut self, it: FastItem) {
        self.items.push(it);
        self.total_len += it.len();
        self.work += it.work(usize::MAX);
        self.max_len = self.max_len.max(it.len());
    }
}

impl Drop for FastBatch<'_> {
    fn drop(&mut self) {
        // SAFETY: `_py: Python<'py>` proves the GIL is held when FastBatch drops.
        unsafe {
            for it in &self.items {
                pyo3::ffi::Py_DECREF(it.obj);
            }
        }
    }
}

/// Direct CPython `PyList`/`PyTuple` fast extractor: inspects `PyASCIIObject` /
/// `PyCompactUnicodeObject` / `PyBytesObject` inline with zero `PyIter_Next` and
/// zero C-API calls per item. Returns `None` on any non-exact type or unsupported
/// Python runtime so the caller falls back cleanly to `extract::<Vec<TextArg>>()`.
fn try_extract_fast_batch<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> Option<FastBatch<'py>> {
    #[cfg(all(Py_3_12, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
    unsafe {
        use pyo3::ffi;
        let lp = obj.as_ptr();
        let (is_list, n) = if ffi::PyList_CheckExact(lp) != 0 {
            (true, ffi::PyList_GET_SIZE(lp) as usize)
        } else if ffi::PyTuple_CheckExact(lp) != 0 {
            (false, ffi::PyTuple_GET_SIZE(lp) as usize)
        } else {
            return None;
        };
        // more text than this gets several threads anyway
        const LOOK: usize = 1 << 18;
        let mut batch = FastBatch {
            items: Vec::with_capacity(n),
            total_len: 0,
            work: 0,
            max_len: 0,
            has_bytes: false,
            _py: py,
        };
        let ascii_off = std::mem::size_of::<ffi::PyASCIIObject>();
        let compact_off = std::mem::size_of::<ffi::PyCompactUnicodeObject>();
        for i in 0..n {
            let p = if is_list {
                ffi::PyList_GET_ITEM(lp, i as ffi::Py_ssize_t)
            } else {
                ffi::PyTuple_GET_ITEM(lp, i as ffi::Py_ssize_t)
            };
            if ffi::PyUnicode_CheckExact(p) != 0 {
                let data = ffi::PyUnicode_DATA(p) as *const u8;
                let diff = (data as usize).wrapping_sub(p as usize);
                if diff == ascii_off {
                    let len = ffi::PyUnicode_GET_LENGTH(p) as usize;
                    if len > FAST_LEN_MASK {
                        return None;
                    }
                    ffi::Py_INCREF(p);
                    batch.push(FastItem::new(p, data, len, FAST_ASCII, false));
                } else if diff == compact_off {
                    let c = p as *const ffi::PyCompactUnicodeObject;
                    if !(*c).utf8.is_null() {
                        let len = (*c).utf8_length as usize;
                        if len > FAST_LEN_MASK {
                            return None;
                        }
                        ffi::Py_INCREF(p);
                        batch.push(FastItem::new(p, (*c).utf8 as *const u8, len, FAST_UTF8, batch.total_len < LOOK));
                    } else {
                        let len = ffi::PyUnicode_GET_LENGTH(p) as usize;
                        if len > FAST_LEN_MASK {
                            return None;
                        }
                        let tag = match ffi::PyUnicode_KIND(p) {
                            1 => FAST_WIDE1,
                            2 => FAST_WIDE2,
                            4 => FAST_WIDE4,
                            _ => return None,
                        };
                        ffi::Py_INCREF(p);
                        batch.push(FastItem::new(p, data, len, tag, batch.total_len < LOOK));
                    }
                } else {
                    return None;
                }
            } else if ffi::PyBytes_CheckExact(p) != 0 {
                let len = ffi::Py_SIZE(p) as usize;
                if len > FAST_LEN_MASK {
                    return None;
                }
                let ptr = ffi::PyBytes_AS_STRING(p) as *const u8;
                ffi::Py_INCREF(p);
                batch.has_bytes = true;
                batch.push(FastItem::new(p, ptr, len, FAST_RAW, batch.total_len < LOOK));
            } else {
                return None;
            }
        }
        Some(batch)
    }
    #[cfg(not(all(Py_3_12, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
    {
        let _ = (py, obj);
        None
    }
}

fn bad_fast_to_pyerr(py: Python<'_>, batch: &FastBatch<'_>, err: BadInput) -> PyErr {
    match err {
        BadInput::Bytes(i) => PyValueError::new_err(format!("item {i}: bytes are not valid UTF-8")),
        BadInput::Wide(i) => {
            if let Some(it) = batch.items.get(i) {
                let mut n: pyo3::ffi::Py_ssize_t = 0;
                // SAFETY: `it.obj` is a live Python str owned by `batch`; GIL is held.
                let p = unsafe { pyo3::ffi::PyUnicode_AsUTF8AndSize(it.obj, &mut n) };
                if p.is_null() {
                    return PyErr::fetch(py);
                }
            }
            PyValueError::new_err("str is not encodable as UTF-8")
        }
    }
}

/// Convert a `BadInput` from the detached Rust engine into the canonical Python
/// exception (holding the GIL).
fn bad_input_to_pyerr(py: Python<'_>, texts: &[TextArg], err: BadInput) -> PyErr {
    match err {
        BadInput::Bytes(i) => PyValueError::new_err(format!("item {i}: bytes are not valid UTF-8")),
        BadInput::Wide(i) => match texts.get(i).and_then(TextArg::wide) {
            Some(w) => match w._obj.bind(py).extract::<PyBackedStr>() {
                Err(e) => e,
                Ok(_) => PyValueError::new_err("str is not encodable as UTF-8"),
            },
            None => PyValueError::new_err("str is not encodable as UTF-8"),
        },
    }
}

impl TextArg {
    fn wide(&self) -> Option<&WideStr> {
        match self {
            TextArg::Str(t) => t.wide(),
            TextArg::Bytes(_) => None,
        }
    }
}

fn texts_as_str<'a>(items: &'a [TextArg], wide: &'a WideCopies) -> PyResult<Vec<&'a str>> {
    fn validate(b: &[u8]) -> bool {
        const PIECE: usize = 1 << 20;
        if b.len() < 4 * PIECE || !parallel_ok() {
            return simdutf8::basic::from_utf8(b).is_ok();
        }
        let mut cuts = vec![0usize];
        let mut p = PIECE;
        while p < b.len() {
            while p < b.len() && b[p] & 0xC0 == 0x80 {
                p += 1;
            }
            cuts.push(p);
            p += PIECE;
        }
        cuts.push(b.len());
        cuts.dedup();
        cuts.par_windows(2).all(|w| simdutf8::basic::from_utf8(&b[w[0]..w[1]]).is_ok())
    }
    // wide strs are already UTF-8 (in `wide`): mark their slots, fill after
    fn one((i, t): (usize, &TextArg)) -> PyResult<&str> {
        match t {
            TextArg::Str(PyText::Utf8(s)) => Ok(&**s),
            TextArg::Str(PyText::Wide(_)) => Ok(""),
            TextArg::Bytes(b) => {
                let bytes: &[u8] = b;
                if validate(bytes) {
                    // SAFETY: validated as UTF-8 just above.
                    Ok(unsafe { std::str::from_utf8_unchecked(bytes) })
                } else {
                    Err(PyValueError::new_err(format!("item {i}: bytes are not valid UTF-8")))
                }
            }
        }
    }
    // many items: validate them in parallel too (a 200 MB batch of small docs
    // would otherwise be checked serially on the calling thread)
    let mut out: Vec<&str> = if items.len() >= 64 && parallel_ok() {
        items.par_iter().enumerate().with_min_len(32).map(one).collect::<PyResult<_>>()?
    } else {
        items.iter().enumerate().map(one).collect::<PyResult<_>>()?
    };
    let mut w = wide.iter();
    for (o, t) in out.iter_mut().zip(items) {
        if t.wide().is_some() {
            *o = w.next().expect("one copy per wide item");
        }
    }
    Ok(out)
}

/// A token buffer handed to numpy WITHOUT a copy: it owns the `Vec<u32>` the
/// encoder filled (in parallel) and exposes it through the buffer protocol, so
/// `numpy.frombuffer(buf, "uint32")` views that memory directly and keeps the
/// owner alive via `array.base`. (A `bytearray` would first be zero-filled on
/// one thread with the GIL held — ~40 MB of memset for a 50 MB batch.)
/// Held as a raw pointer so writes through the (writable) numpy array never
/// alias a live Rust reference.
#[pyclass(module = "tuetoken", frozen)]
struct TokenBuffer {
    ptr: *mut u8,
    bytes: usize,
    owned: Owned,
}

/// Raw parts of the Vec a TokenBuffer owns (element type decides the layout
/// it is freed with).
enum Owned {
    U8(*mut u8, usize, usize),
    U16(*mut u16, usize, usize),
    U32(*mut u32, usize, usize),
    I64(*mut i64, usize, usize),
}

// SAFETY: TokenBuffer exclusively owns its allocation (like a Vec); Rust never
// reads or writes it after construction except to free it in Drop.
unsafe impl Send for TokenBuffer {}
unsafe impl Sync for TokenBuffer {}

impl TokenBuffer {
    fn new(v: Vec<u32>) -> Self {
        let mut v = std::mem::ManuallyDrop::new(v);
        let (p, l, c) = (v.as_mut_ptr(), v.len(), v.capacity());
        TokenBuffer { ptr: p as *mut u8, bytes: l * 4, owned: Owned::U32(p, l, c) }
    }

    fn new_u8(v: Vec<u8>) -> Self {
        let mut v = std::mem::ManuallyDrop::new(v);
        let (p, l, c) = (v.as_mut_ptr(), v.len(), v.capacity());
        TokenBuffer { ptr: p, bytes: l, owned: Owned::U8(p, l, c) }
    }

    fn new_u16(v: Vec<u16>) -> Self {
        let mut v = std::mem::ManuallyDrop::new(v);
        let (p, l, c) = (v.as_mut_ptr(), v.len(), v.capacity());
        TokenBuffer { ptr: p as *mut u8, bytes: l * 2, owned: Owned::U16(p, l, c) }
    }

    fn new_i64(v: Vec<i64>) -> Self {
        let mut v = std::mem::ManuallyDrop::new(v);
        let (p, l, c) = (v.as_mut_ptr(), v.len(), v.capacity());
        TokenBuffer { ptr: p as *mut u8, bytes: l * 8, owned: Owned::I64(p, l, c) }
    }
}

impl Drop for TokenBuffer {
    fn drop(&mut self) {
        // SAFETY: the raw parts came from a Vec of that element type we own.
        unsafe {
            match self.owned {
                Owned::U8(p, l, c) => spare::keep(Vec::from_raw_parts(p, l, c)),
                Owned::U16(p, l, c) => spare::keep(Vec::from_raw_parts(p, l, c)),
                Owned::U32(p, l, c) => spare::keep(Vec::from_raw_parts(p, l, c)),
                Owned::I64(p, l, c) => spare::keep(Vec::from_raw_parts(p, l, c)),
            }
        }
    }
}

#[pymethods]
impl TokenBuffer {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(pyo3::exceptions::PyBufferError::new_err("View is null"));
        }
        let (ptr, len) = {
            let me = slf.get();
            (me.ptr, me.bytes)
        };
        static FORMAT: &[u8] = b"B\0";
        // SAFETY: `view` is a valid Py_buffer to fill; `ptr` stays valid while the
        // view holds a reference to `slf` (stored in view.obj).
        unsafe {
            (*view).obj = slf.into_any().into_ptr();
            (*view).buf = ptr as *mut std::os::raw::c_void;
            (*view).len = len as isize;
            (*view).readonly = 0;
            (*view).itemsize = 1;
            (*view).format = if flags & pyo3::ffi::PyBUF_FORMAT == pyo3::ffi::PyBUF_FORMAT {
                FORMAT.as_ptr() as *mut std::os::raw::c_char
            } else {
                std::ptr::null_mut()
            };
            (*view).ndim = 1;
            (*view).shape = if flags & pyo3::ffi::PyBUF_ND == pyo3::ffi::PyBUF_ND {
                &mut (*view).len
            } else {
                std::ptr::null_mut()
            };
            (*view).strides = if flags & pyo3::ffi::PyBUF_STRIDES == pyo3::ffi::PyBUF_STRIDES {
                &mut (*view).itemsize
            } else {
                std::ptr::null_mut()
            };
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut pyo3::ffi::Py_buffer) {}

    fn __len__(&self) -> usize {
        self.bytes
    }
}

/// Unique id per Tokenizer instance (never reused), so a thread-local cache can
/// tell whose results it holds even if a dropped tokenizer's address is reused.
static NEXT_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl Tokenizer {
    /// `task(range)` for parts of `0..n` of about the same `weight` (bytes of
    /// work), on several threads. One part for one thread or little work.
    fn par_ranges(&self, num_threads: usize, n: usize, weight: impl Fn(usize) -> usize, task: impl Fn(std::ops::Range<usize>) + Sync) {
        const TASK_MIN: usize = 4096;
        const PAR_MIN_BYTES: usize = 65_536;
        let total: usize = if num_threads == 1 || n <= 1 { 0 } else { (0..n).map(&weight).sum() };
        if total < PAR_MIN_BYTES || !parallel_ok() {
            return task(0..n);
        }
        let nt = Self::threads_for(num_threads);
        let unit = (total / (nt * 16)).max(TASK_MIN);
        let mut tasks = Vec::with_capacity(total / unit + 2);
        let (mut lo, mut acc) = (0, 0);
        for i in 0..n {
            acc += weight(i).max(1);
            if acc >= unit || i + 1 == n {
                tasks.push(lo..i + 1);
                (lo, acc) = (i + 1, 0);
            }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        Self::on_threads(num_threads, nt, tasks.len(), || {
            while let Some(range) = tasks.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                task(range.clone());
            }
        });
    }

    /// `fill(r, row, row)` for the `rows` rows, `width` long, of two matrices
    /// in the unused capacity of `a` and `b`.
    fn fill_rows<A: Send, B: Send>(
        &self,
        num_threads: usize,
        rows: usize,
        width: usize,
        a: &mut Vec<A>,
        b: &mut Vec<B>,
        fill: impl Fn(usize, &mut [std::mem::MaybeUninit<A>], &mut [std::mem::MaybeUninit<B>]) + Sync,
    ) {
        let (a, b) = (&mut a.spare_capacity_mut()[..rows * width], &mut b.spare_capacity_mut()[..rows * width]);
        let (a, b) = (Slots(a.as_mut_ptr()), Slots(b.as_mut_ptr()));
        // filling is about ten times as fast as encoding
        let weight = width * (std::mem::size_of::<A>() + std::mem::size_of::<B>()) / 8;
        self.par_ranges(num_threads, rows, |_| weight, |range| {
            for r in range {
                // SAFETY: inside the two slices; no other task has row `r`
                unsafe {
                    let a = std::slice::from_raw_parts_mut(a.at(r * width), width);
                    let b = std::slice::from_raw_parts_mut(b.at(r * width), width);
                    fill(r, a, b);
                }
            }
        });
    }

    /// Map `f` over `items` with `par_ranges`. Used by all *_batch methods.
    fn par_over<T: Sync, R: Send>(
        &self,
        num_threads: usize,
        items: &[T],
        weight: impl Fn(&T) -> usize + Sync,
        f: impl Fn(&T) -> R + Sync,
    ) -> Vec<R> {
        let mut out: Vec<R> = Vec::with_capacity(items.len());
        let to = Slots(out.as_mut_ptr());
        self.par_ranges(num_threads, items.len(), |i| weight(&items[i]), |range| {
            for i in range {
                // SAFETY: within the capacity; no other task has item `i`
                unsafe { to.at(i).write(f(&items[i])) };
            }
        });
        // SAFETY: the ranges cover all items, and all are done
        unsafe { out.set_len(items.len()) };
        out
    }

    /// `par_over` for `str` batch items; `wide` = `wide_texts(texts)`.
    fn par_texts<R: Send>(&self, num_threads: usize, texts: &[PyText], wide: &WideCopies, f: impl Fn(&str) -> R + Sync) -> Vec<R> {
        let views = text_views(texts, wide);
        self.par_over(num_threads, &views, |t| t.len(), |t| f(t))
    }

    /// Bytes of text from which on a call gives up the GIL. Getting it back
    /// costs several microseconds if other threads want it too, as much as
    /// encoding 4 to 8 KB, and up to CPython's switch interval of 5 ms if one of
    /// them runs Python code all the time.
    const DETACH_MIN: usize = 8192;

    fn ints(&self, py: Python<'_>) -> &Ints {
        self.int_table.get_or_init(|| {
            let pool = int_pool::grow(self.vocab_size);
            let n = if pool.is_some() { 0 } else { self.vocab_size as u64 };
            Ints { pool, table: (0..n).map(|i| i.into_pyobject(py).unwrap().into_any().unbind()).collect() }
        })
    }

    /// Cold fallback for out-of-table token IDs in `fill_pylist_prefetched`.
    /// Kept out-of-line so the hot loop preserves all caller-saved registers
    /// (`ip`, `tp`, `ob_item`) with zero stack spills.
    #[cold]
    #[inline(never)]
    unsafe fn alloc_pylong_tagged(t: u32) -> usize {
        (pyo3::ffi::PyLong_FromUnsignedLong(t as _) as usize) | 1
    }

    /// `list[list[int]]` for `rows`, filled in parallel (pointers into the pool
    /// stored in fresh, untracked lists, GIL released). Ids outside the pool
    /// (rare) are filled afterwards under the GIL.
    #[cfg(not(any(PyPy, GraalPy)))]
    fn rows_to_pylists_par<'py>(&self, py: Python<'py>, pool: int_pool::Pool, rows: &[&[u32]], num_threads: usize) -> Bound<'py, PyList> {
        use pyo3::ffi;
        // SAFETY: every list is new and private until it is put into `outer`;
        // each slot is written exactly once (an owned ref: the ints are
        // immortal, so no refcount changes, which keeps the fill thread-safe).
        unsafe {
            let lists: Vec<usize> = rows
                .iter()
                .map(|r| {
                    let l = ffi::PyList_New(r.len() as ffi::Py_ssize_t);
                    assert!(!l.is_null(), "list alloc");
                    untrack_int_list(l);
                    l as usize
                })
                .collect();
            let idx: Vec<usize> = (0..rows.len()).collect();
            let done: Vec<bool> = py.detach(|| {
                self.par_over(num_threads, &idx, |&i| rows[i].len() * 8, |&i| pool.fill(rows[i], (*(lists[i] as *mut ffi::PyListObject)).ob_item))
            });
            for (i, _) in done.iter().enumerate().filter(|(_, &d)| !d) {
                Self::fill_outside(pool, rows[i], (*(lists[i] as *mut ffi::PyListObject)).ob_item);
            }
            let outer = ffi::PyList_New(rows.len() as ffi::Py_ssize_t);
            assert!(!outer.is_null(), "list alloc");
            for (i, &l) in lists.iter().enumerate() {
                ffi::PyList_SET_ITEM(outer, i as ffi::Py_ssize_t, l as *mut ffi::PyObject);
            }
            Bound::from_owned_ptr(py, outer).cast_into_unchecked()
        }
    }

    /// The ids that [`int_pool::Pool::fill`] could not do: ordinary ints.
    #[cfg(not(any(PyPy, GraalPy)))]
    #[cold]
    unsafe fn fill_outside(pool: int_pool::Pool, ids: &[u32], dst: *mut *mut pyo3::ffi::PyObject) {
        for (i, &t) in ids.iter().enumerate().filter(|(_, &t)| t as usize >= pool.len()) {
            let p = pyo3::ffi::PyLong_FromUnsignedLong(t as _);
            assert!(!p.is_null(), "int alloc");
            *dst.add(i) = p;
        }
    }

    /// Whether `rows_to_pylists_par` applies.
    #[cfg(not(any(PyPy, GraalPy)))]
    fn par_lists_ok(&self, ntoks: usize, nrows: usize, num_threads: usize) -> bool {
        const PAR_LISTS_MIN_TOKS: usize = 1 << 16;
        num_threads != 1 && nrows > 1 && ntoks >= PAR_LISTS_MIN_TOKS && parallel_ok()
    }

    /// Fill `list[base_idx .. base_idx + ids.len()]` with owned `PyLong` refs
    /// from `table` using a 2-stage 16-slot software-prefetched ring:
    /// - Stage 0 (`i + 32`): prefetch `&table[ids[i + 32]]`
    /// - Stage 1 (`i + 16`): resolve pointer `p = table[ids[i + 16]]` & issue
    ///   write-intent prefetch `prefetch_write(p)` (`prefetchw` on x86_64 /
    ///   `prfm pstl1keep` on ARM64) for `p->ob_refcnt`
    /// - Stage 2 (`i`): `Py_INCREF(p)` (now L1d-resident in Exclusive state!)
    ///   + direct store into hoisted `ob_item[i]`.
    #[inline]
    unsafe fn fill_pylist_prefetched(
        ints: &Ints,
        ids: &[u32],
        list: *mut pyo3::ffi::PyObject,
        base_idx: usize,
    ) {
        use pyo3::ffi;
        let n = ids.len();
        if n == 0 {
            return;
        }
        #[cfg(not(any(PyPy, GraalPy)))]
        let ob_item = (*(list as *mut ffi::PyListObject)).ob_item.add(base_idx);
        #[cfg(not(any(PyPy, GraalPy)))]
        if let Some(pool) = ints.pool {
            if !pool.fill(ids, ob_item) {
                Self::fill_outside(pool, ids, ob_item);
            }
            return;
        }
        let tlen = ints.table.len();
        let tp = ints.table.as_ptr();
        let ip = ids.as_ptr();

        #[inline(always)]
        unsafe fn write_item(
            #[cfg(not(any(PyPy, GraalPy)))] ob_item: *mut *mut ffi::PyObject,
            #[cfg(any(PyPy, GraalPy))] list: *mut ffi::PyObject,
            #[cfg(any(PyPy, GraalPy))] base_idx: usize,
            i: usize,
            p: *mut ffi::PyObject,
        ) {
            #[cfg(not(any(PyPy, GraalPy)))]
            {
                *ob_item.add(i) = p;
            }
            #[cfg(any(PyPy, GraalPy))]
            {
                ffi::PyList_SET_ITEM(list, (base_idx + i) as ffi::Py_ssize_t, p);
            }
        }

        // Short slice: straight loop with hoisted ob_item.
        if n < 24 {
            for i in 0..n {
                let t = *ip.add(i) as usize;
                let obj = if t < tlen {
                    let p = (*tp.add(t)).as_ptr();
                    ffi::Py_INCREF(p);
                    p
                } else {
                    ffi::PyLong_FromUnsignedLong(t as _)
                };
                #[cfg(not(any(PyPy, GraalPy)))]
                write_item(ob_item, i, obj);
                #[cfg(any(PyPy, GraalPy))]
                write_item(list, base_idx, i, obj);
            }
            return;
        }

        // Bit 0 of a tagged usize pointer is 1 iff freshly allocated via
        // `PyLong_FromUnsignedLong` (already owns refcount 1, no Py_INCREF).
        #[inline(always)]
        unsafe fn resolve_and_pf(tp: *const Py<PyAny>, tlen: usize, t: u32) -> usize {
            let ti = t as usize;
            if ti < tlen {
                let p = (*tp.add(ti)).as_ptr();
                chunk_table::prefetch_write(p as *const u8);
                p as usize
            } else {
                Tokenizer::alloc_pylong_tagged(t)
            }
        }

        const RING: usize = 16;
        let mut ring = [std::mem::MaybeUninit::<usize>::uninit(); RING];
        for (j, slot) in ring.iter_mut().enumerate() {
            let pt = *ip.add(j + RING) as usize;
            if pt < tlen {
                chunk_table::prefetch(tp.add(pt) as *const u8);
            }
            slot.write(resolve_and_pf(tp, tlen, *ip.add(j)));
        }

        let ring_p = ring.as_mut_ptr() as *mut usize;
        let steady = n.saturating_sub(2 * RING);
        for i in 0..steady {
            let slot = i & (RING - 1);
            let tagged = *ring_p.add(slot);
            let pt = *ip.add(i + 2 * RING) as usize;
            if pt < tlen {
                chunk_table::prefetch(tp.add(pt) as *const u8);
            }
            *ring_p.add(slot) = resolve_and_pf(tp, tlen, *ip.add(i + RING));
            let p = (tagged & !1usize) as *mut ffi::PyObject;
            if (tagged & 1) == 0 {
                ffi::Py_INCREF(p);
            }
            #[cfg(not(any(PyPy, GraalPy)))]
            write_item(ob_item, i, p);
            #[cfg(any(PyPy, GraalPy))]
            write_item(list, base_idx, i, p);
        }
        for i in steady..n {
            let slot = i & (RING - 1);
            let tagged = *ring_p.add(slot);
            if i + RING < n {
                *ring_p.add(slot) = resolve_and_pf(tp, tlen, *ip.add(i + RING));
            }
            let p = (tagged & !1usize) as *mut ffi::PyObject;
            if (tagged & 1) == 0 {
                ffi::Py_INCREF(p);
            }
            #[cfg(not(any(PyPy, GraalPy)))]
            write_item(ob_item, i, p);
            #[cfg(any(PyPy, GraalPy))]
            write_item(list, base_idx, i, p);
        }
    }

    /// `list[int]` of `n` items that `fill` writes.
    ///
    /// # Safety
    /// `fill` writes `n` owned references and runs no Python code.
    #[cfg(not(any(PyPy, GraalPy)))]
    #[inline]
    unsafe fn new_int_list<'py>(py: Python<'py>, n: usize, fill: impl FnOnce(*mut *mut pyo3::ffi::PyObject)) -> Bound<'py, PyList> {
        use pyo3::ffi;
        let list = ffi::PyList_New(n as ffi::Py_ssize_t);
        assert!(!list.is_null(), "list alloc");
        untrack_int_list(list);
        if n != 0 {
            fill((*(list as *mut ffi::PyListObject)).ob_item);
        }
        Bound::from_owned_ptr(py, list).cast_into_unchecked()
    }

    /// Write the objects of `ids` to `to`.
    ///
    /// # Safety
    /// Room for them at `to`; the GIL is held.
    #[cfg(not(any(PyPy, GraalPy)))]
    #[inline]
    unsafe fn fill_ids(pool: int_pool::Pool, ids: &[u32], to: *mut *mut pyo3::ffi::PyObject) {
        if !pool.fill(ids, to) {
            Self::fill_outside(pool, ids, to);
        }
    }

    /// `ids` -> Python list[int], reusing the pre-built int objects.
    fn to_pylist<'py>(&self, py: Python<'py>, ids: &[u32]) -> Bound<'py, PyList> {
        let ints = self.ints(py);
        #[cfg(not(any(PyPy, GraalPy)))]
        if let Some(pool) = ints.pool {
            // SAFETY: `fill_ids` writes `ids.len()` references
            return unsafe { Self::new_int_list(py, ids.len(), |to| Self::fill_ids(pool, ids, to)) };
        }
        // SAFETY: PyList_New(n) returns a new list with n NULL slots, each of which
        // we fill exactly once with an owned reference (PyList_SET_ITEM steals it).
        unsafe {
            let list = pyo3::ffi::PyList_New(ids.len() as pyo3::ffi::Py_ssize_t);
            if list.is_null() {
                return PyList::new(py, ids).expect("list alloc");
            }
            untrack_int_list(list);
            Self::fill_pylist_prefetched(ints, ids, list, 0);
            Bound::from_owned_ptr(py, list).cast_into_unchecked()
        }
    }

    /// Python list-of-lists from one contiguous token buffer + per-doc counts.
    fn data_to_pylists<'py>(&self, py: Python<'py>, data: &[u32], doc_counts: &[usize], num_threads: usize) -> Bound<'py, PyList> {
        let ints = self.ints(py);
        #[cfg(not(any(PyPy, GraalPy)))]
        if let Some(pool) = ints.pool.filter(|_| self.par_lists_ok(data.len(), doc_counts.len(), num_threads)) {
            let mut rows = Vec::with_capacity(doc_counts.len());
            let mut off = 0usize;
            for &c in doc_counts {
                rows.push(&data[off..off + c]);
                off += c;
            }
            return self.rows_to_pylists_par(py, pool, &rows, num_threads);
        }
        let tlen = ints.table.len();
        let tp = ints.table.as_ptr();
        let dlen = data.len();
        let mut off = 0usize;
        // SAFETY: each new list's slots are filled exactly once with owned refs.
        unsafe {
            let outer = pyo3::ffi::PyList_New(doc_counts.len() as pyo3::ffi::Py_ssize_t);
            assert!(!outer.is_null(), "list alloc");
            for (d, &c) in doc_counts.iter().enumerate() {
                let inner = pyo3::ffi::PyList_New(c as pyo3::ffi::Py_ssize_t);
                assert!(!inner.is_null(), "list alloc");
                untrack_int_list(inner);
                if c >= 24 || ints.pool.is_some() {
                    Self::fill_pylist_prefetched(ints, &data[off..off + c], inner, 0);
                } else {
                    for k in 0..c {
                        let gi = off + k;
                        if gi + 16 < dlen {
                            let pt = *data.get_unchecked(gi + 16) as usize;
                            if pt < tlen {
                                chunk_table::prefetch(tp.add(pt) as *const u8);
                            }
                        }
                        let t = *data.get_unchecked(gi);
                        let obj = if (t as usize) < tlen {
                            let p = (*tp.add(t as usize)).as_ptr();
                            pyo3::ffi::Py_INCREF(p);
                            p
                        } else {
                            pyo3::ffi::PyLong_FromUnsignedLong(t as _)
                        };
                        pyo3::ffi::PyList_SET_ITEM(inner, k as pyo3::ffi::Py_ssize_t, obj);
                    }
                }
                off += c;
                pyo3::ffi::PyList_SET_ITEM(outer, d as pyo3::ffi::Py_ssize_t, inner);
            }
            Bound::from_owned_ptr(py, outer).cast_into_unchecked()
        }
    }

    /// Python list-of-lists directly from flat per-chunk `(buf, ends)` pairs
    /// (zero intermediate flat concatenation copy).
    fn chunks_to_pylists<'py>(
        &self,
        py: Python<'py>,
        chunks: &[(Vec<u32>, Vec<usize>)],
        num_threads: usize,
    ) -> Bound<'py, PyList> {
        let nrows: usize = chunks.iter().map(|(_, e)| e.len()).sum();
        let ints = self.ints(py);
        #[cfg(not(any(PyPy, GraalPy)))]
        if let Some(pool) = ints.pool.filter(|_| self.par_lists_ok(chunks.iter().map(|(d, _)| d.len()).sum(), nrows, num_threads)) {
            let mut rows = Vec::with_capacity(nrows);
            for (data, ends) in chunks {
                let mut off = 0usize;
                for &end in ends {
                    rows.push(&data[off..end]);
                    off = end;
                }
            }
            return self.rows_to_pylists_par(py, pool, &rows, num_threads);
        }
        let tlen = ints.table.len();
        let tp = ints.table.as_ptr();
        // SAFETY: each new list's slots are filled exactly once with owned refs.
        unsafe {
            let outer = pyo3::ffi::PyList_New(nrows as pyo3::ffi::Py_ssize_t);
            assert!(!outer.is_null(), "list alloc");
            let mut row = 0usize;
            for (data, ends) in chunks {
                let dlen = data.len();
                let mut off = 0usize;
                for &end in ends {
                    let c = end - off;
                    let inner = pyo3::ffi::PyList_New(c as pyo3::ffi::Py_ssize_t);
                    assert!(!inner.is_null(), "list alloc");
                    untrack_int_list(inner);
                    if c >= 24 || ints.pool.is_some() {
                        Self::fill_pylist_prefetched(ints, &data[off..end], inner, 0);
                    } else {
                        for k in 0..c {
                            let gi = off + k;
                            if gi + 16 < dlen {
                                let pt = *data.get_unchecked(gi + 16) as usize;
                                if pt < tlen {
                                    chunk_table::prefetch(tp.add(pt) as *const u8);
                                }
                            }
                            let t = *data.get_unchecked(gi);
                            let obj = if (t as usize) < tlen {
                                let p = (*tp.add(t as usize)).as_ptr();
                                pyo3::ffi::Py_INCREF(p);
                                p
                            } else {
                                pyo3::ffi::PyLong_FromUnsignedLong(t as _)
                            };
                            pyo3::ffi::PyList_SET_ITEM(inner, k as pyo3::ffi::Py_ssize_t, obj);
                        }
                    }
                    off = end;
                    pyo3::ffi::PyList_SET_ITEM(outer, row as pyo3::ffi::Py_ssize_t, inner);
                    row += 1;
                }
            }
            Bound::from_owned_ptr(py, outer).cast_into_unchecked()
        }
    }

    /// Run `f` with the GIL released only when the input is big enough to pay off.
    #[inline]
    fn maybe_detach<T: Send>(&self, py: Python<'_>, len: usize, f: impl FnOnce() -> T + Send) -> T {
        if len < Self::DETACH_MIN {
            f()
        } else {
            py.detach(f)
        }
    }


    /// Build the whole-chunk table: for every vocab token whose bytes are a
    /// plausible pre-token (1..=15 bytes), verify whether those bytes encode to
    /// ONE token under this tokenizer's exact BPE rules.
    ///
    /// For monotonic ByteLevel BPE (`byte_fast && monotonic && ignore_lookup.is_none()`),
    /// we prove self-encoding directly on the merge DAG in parallel (~3.7 boundary-spine
    /// probes per token instead of full BPE merges): token `tg = (t1, t2)` at rank `r`
    /// self-encodes iff `t1` and `t2` self-encode, `bytes(t1) ++ bytes(t2) == bytes(tg)`,
    /// `map.lookup_rank(t1, t2) == r`, and walking the right spine of `t1` & left spine
    /// of `t2` bottom-up in exact canonical rank order finds no preempting cross-boundary
    /// merge (`< lu` against left-spine merges, `<= rv` against right-spine merges).
    /// Any token not proven by the fast DAG check falls back to exact `self.emit`,
    /// guaranteeing 100% identical output for every possible vocabulary.
    fn build_chunk_table(&mut self) {
        if self.singleton_eow.is_some() || self.byte_fallback {
            // - Models with `end_of_word_suffix` (e.g. CLIP `</w>`) store the suffix
            //   in `byte_span`, whereas pre-token chunks arrive without it.
            // - `byte_fallback` / SentencePiece models (Gemma-2/3, Mistral, Phi-3.5, Yi-1.5)
            //   have 50-60K non-monotonic / multi-prod merges; empirically skipping the
            //   12.6 MB static `ChunkTable` cuts startup ~1.8-2.0x (-16..17 ms on Gemma-2/3),
            //   saves 12.6 MB RAM, AND improves cold 1T encode +11-21% by keeping our
            //   2 MiB frequency-ranked `dense` matrix + `SharedTable` hot in L2 cache!
            self.chunk_table = chunk_table::ChunkTable::empty();
            return;
        }
        let this = &*self;
        let n_vocab = this.byte_span.len();
        let emit_one = |s: &mut Scratch, id: u32| -> Option<(&[u8], u32)> {
            let (off, len) = this.byte_span[id as usize];
            let b = &this.byte_arena[off as usize..(off + len) as usize];
            s.out.clear();
            this.emit(b, s, Merge::Auto);
            if s.out.len() != 1 {
                return None;
            }
            Some((b, s.out[0]))
        };

        let pairs: Vec<(&[u8], u32)> = if this.ignore_merges {
            // Under `ignore_merges: true`, every vocab token `1..=15B` wins directly
            // over BPE merges (first-ID-wins on duplicates, which `ChunkTable` preserves).
            let mut pairs: Vec<(&[u8], u32)> = Vec::with_capacity(n_vocab);
            for (id, &(off, len)) in this.byte_span.iter().enumerate() {
                if len >= 1 && (len as usize) <= chunk_table::MAX_KEY {
                    pairs.push((&this.byte_arena[off as usize..(off + len) as usize], id as u32));
                }
            }
            pairs
        } else {
            // Generalized O(N) local-monotonic DAG self-encoding verifier for ALL ByteLevel
            // models (both globally monotonic models and locally-monotonic models with rare
            // rank inversions such as Qwen3.6-35B with 23 inverted tokens out of 248K).
            //
            // Strong-induction proof:
            //   1. Mark the 256 byte singletons as atomic leaves (`is_leaf[sid] = true`,
            //      `prod[sid] = LEAF`).
            //   2. For every non-leaf `tg`, record its FIRST (lowest-rank) merge `(t1, t2, r)`.
            //   3. `verify_self_enc_range` checks in parallel (with SIMD MergeMap probing) that:
            //      - `bytes(t1) + bytes(t2) == bytes(tg)` and `lookup(t1, t2) == (r, tg)`,
            //      - every edge along `right_spine(t1)` and `left_spine(t2)` has strictly
            //        decreasing rank `cr < nxt_r` down to a `LEAF`, and
            //      - no cross-seam merge `(u, v)` fires earlier than its enclosing internal merge.
            //   4. Propagate `self_enc` in ascending merge-rank order `r`: since `local_ok[tg]`
            //      requires `prod[t1].2 < r` and `prod[t2].2 < r` (or `LEAF`), both children are
            //      already finalized at rank `r`. Any unproven or rank-inverted token falls back
            //      to exact `emit_one`, guaranteeing 100% bit-for-bit identical output.
            const LEAF: u32 = u32::MAX;
            let mut is_leaf = vec![false; n_vocab];
            for b in 0..256usize {
                if this.singleton[b] >= 0 {
                    let sid = this.singleton_u32[b] as usize;
                    if sid < n_vocab {
                        let (off, len) = this.byte_span[sid];
                        if len == 1 && this.byte_arena[off as usize] == b as u8 {
                            is_leaf[sid] = true;
                        }
                    }
                }
            }

            let mut prod: Vec<(u32, u32, u32)> = vec![(0, 0, LEAF); n_vocab];
            for (r, &(t1, t2, tg)) in this.raw_merges.iter().enumerate() {
                let tgi = tg as usize;
                if (t1 as usize) < n_vocab
                    && (t2 as usize) < n_vocab
                    && tgi < n_vocab
                    && !is_leaf[tgi]
                    && prod[tgi].2 == LEAF
                {
                    prod[tgi] = (t1, t2, r as u32);
                }
            }
            let mut local_ok = vec![false; n_vocab];
            if parallel_ok() {
                local_ok
                    .par_chunks_mut(2048)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        this.map.verify_self_enc_range(
                            &this.byte_arena,
                            &this.byte_span,
                            &prod,
                            ci * 2048,
                            chunk,
                        );
                    });
            } else {
                this.map.verify_self_enc_range(&this.byte_arena, &this.byte_span, &prod, 0, &mut local_ok);
            }

            // Topological propagation in ascending merge-rank order.
            let mut self_enc = is_leaf;
            for (r, &(t1, t2, tg)) in this.raw_merges.iter().enumerate() {
                let tgi = tg as usize;
                if tgi < n_vocab
                    && prod[tgi].2 == r as u32
                    && local_ok[tgi]
                    && self_enc[t1 as usize]
                    && self_enc[t2 as usize]
                {
                    self_enc[tgi] = true;
                }
            }

            let mut pairs: Vec<(&[u8], u32)> = Vec::with_capacity(n_vocab);
            let mut fallback_ids: Vec<u32> = Vec::new();
            for id in 0..n_vocab as u32 {
                let (off, len) = this.byte_span[id as usize];
                if len >= 1 && (len as usize) <= chunk_table::MAX_KEY {
                    if self_enc[id as usize] {
                        pairs.push((&this.byte_arena[off as usize..(off + len) as usize], id));
                    } else {
                        fallback_ids.push(id);
                    }
                }
            }
            if !fallback_ids.is_empty() {
                if parallel_ok() && fallback_ids.len() >= 1024 {
                    let extra: Vec<(&[u8], u32)> = fallback_ids
                        .par_iter()
                        .with_min_len(256)
                        .map_init(Scratch::default, |s, &id| emit_one(s, id))
                        .flatten()
                        .collect();
                    pairs.extend(extra);
                } else {
                    let mut s = Scratch::default();
                    for id in fallback_ids {
                        if let Some(p) = emit_one(&mut s, id) {
                            pairs.push(p);
                        }
                    }
                }
            }
            pairs
        };
        let table = chunk_table::ChunkTable::build_with_parallel(&pairs, parallel_ok());
        // Demand-paged active working-set SharedTable: keep `self.learned`
        // initially empty (512 KiB) so it projects a 200K multilingual vocab
        // down to the exact L2-resident active working set of the user's text
        // (ablated +5-7% faster than blind low-ID pre-seeding). Call `warmup()`
        // with representative domain text to pre-populate for production.
        drop(pairs);
        self.chunk_table = table;
    }

    /// Lazily construct the 16-byte inline decode table (zero startup cost when
    /// decode is not called). Every token `<= 12` bytes stores its payload
    /// inline with precomputed ASCII / special / leading-space flags.
    #[inline]
    fn decode_table(&self) -> &[DecodeEntry] {
        self.decode_table.get_or_init(|| {
            const {
                assert!(std::mem::size_of::<DecodeEntry>() == 16);
                assert!(std::mem::align_of::<DecodeEntry>() == 16);
            }
            let n = self.byte_span.len();
            let mut tbl = Vec::with_capacity(n);
            let arena = self.byte_arena.as_slice();
            let skip = self.special_skip_mask.as_slice();
            for (ti, &(off, len)) in self.byte_span.iter().enumerate() {
                let (off_u, len_u) = (off as usize, len as usize);
                let (m, _) = wide_meta_at(arena, off_u, len_u);
                // (more than `WM_CHARS` characters are not marked complete)
                let ascii = if m & WM_INVALID != 0 { arena[off_u..off_u + len_u].is_ascii() } else { m >> WM_KIND_SHIFT & 3 == 0 && m & WM_COMPLETE != 0 };
                let mut flags = 0u8;
                if !ascii {
                    flags |= DEC_FLAG_NON_ASCII;
                }
                if ti < skip.len() && skip[ti] {
                    flags |= DEC_FLAG_SPECIAL;
                }
                let mut data = [0u8; 12];
                let elen = if len_u <= 12 {
                    match arena.get(off_u..off_u + 16) {
                        Some(b) => {
                            let b = u128::from_le_bytes(b.try_into().unwrap()) & ((1u128 << (8 * len_u)) - 1);
                            data.copy_from_slice(&b.to_le_bytes()[..12]);
                        }
                        None => data[..len_u].copy_from_slice(&arena[off_u..off_u + len_u]),
                    }
                    len_u as u8
                } else {
                    data[0..4].copy_from_slice(&off.to_ne_bytes());
                    data[4..8].copy_from_slice(&len.to_ne_bytes());
                    DEC_OUTLINE_LEN
                };
                let nch = (m & WM_CHARS).min(255) as u16;
                let fast = m & WM_COMPLETE != 0 && (m & WM_CHARS) <= 255;
                let kind = ((m >> WM_KIND_SHIFT) & 3) as u16;
                let wm = nch | kind << 8 | ((1 << kind) - 1) << DW_KIND_SHIFT | if fast { DW_FAST } else { 0 };
                tbl.push(DecodeEntry { data, len: elen, flags, wm });
            }
            tbl
        })
    }

    /// Are the tables for rows of non-Latin text there, or is there enough of
    /// it to pay for building them (some ms)? A row can do without.
    fn wide_ready(&self, ntoks: usize) -> bool {
        const TOKENS: usize = 1 << 17;
        self.wide_decode.get().is_some() || self.wide_toks.fetch_add(ntoks, std::sync::atomic::Ordering::Relaxed) + ntoks >= TOKENS
    }

    /// `wide_meta` of token `ti`.
    #[inline]
    fn wide_meta_of(&self, ti: usize) -> (u32, u16) {
        match self.wide_decode.get() {
            Some(w) => (w.meta[ti], w.piece[ti]),
            None => {
                let (off, len) = self.byte_span[ti];
                wide_meta_at(&self.byte_arena, off as usize, len as usize)
            }
        }
    }

    /// The per-token decoded-text tables (built on first use).
    fn wide_decode(&self) -> &WideDecode {
        self.wide_decode.get_or_init(|| {
            const {
                assert!(std::mem::size_of::<Ucs2Entry>() == 16);
            }
            let n = self.byte_span.len();
            let arena = self.byte_arena.as_slice();
            let skip = self.special_skip_mask.as_slice();
            let (mut meta, mut piece, mut e2, mut arena2) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::new());
            for (ti, &(off, len)) in self.byte_span.iter().enumerate() {
                let bytes = &arena[off as usize..off as usize + len as usize];
                let (mut m, pc) = wide_meta_at(arena, off as usize, len as usize);
                let kind = (m >> WM_KIND_SHIFT) & 3;
                let nch = (m & WM_CHARS) as usize;
                let special = ti < skip.len() && skip[ti];
                let mut e = Ucs2Entry { u: [0; 7], n: if special { U2_SPECIAL } else { 0 } };
                if m & WM_COMPLETE != 0 && kind <= 2 && nch <= U2_COUNT as usize {
                    let txt = std::str::from_utf8(bytes).unwrap_or_default();
                    if nch <= 7 {
                        for (k, c) in txt.chars().enumerate() {
                            e.u[k] = c as u16;
                        }
                    } else {
                        let o = arena2.len() as u32;
                        arena2.extend(txt.chars().map(|c| c as u16));
                        e.u[0] = o as u16;
                        e.u[1] = (o >> 16) as u16;
                    }
                    e.n |= nch as u16 | (kind as u16) << 12 | U2_FAST;
                }
                if special {
                    m |= WM_SPECIAL;
                }
                meta.push(m);
                piece.push(pc);
                e2.push(e);
            }
            arena2.extend([0u16; 16]);
            WideDecode { meta, piece, e2, arena2 }
        })
    }

    /// Whether rows may be built from the per-token tables (no Whisper
    /// filtering or leading-space strip, which only the byte path handles).
    fn wide_ok(&self) -> bool {
        cfg!(not(any(PyPy, GraalPy, Py_LIMITED_API)))
            && self.whisper_ts_begin == u32::MAX
            && self.whisper_sop_id == u32::MAX
            && !self.decode_strip_space
    }

    /// One step of the UTF-8 automaton over a row's tokens (see `utf8_piece`)
    /// for a token that is not complete UTF-8 with `piece` `p`: false if the
    /// row's text cannot be valid UTF-8.
    #[inline(always)]
    fn piece_step(p: u32, need: &mut u32, allowed: &mut u32) -> bool {
        let k_in = p & 3;
        if k_in != 0 && (*allowed >> ((p >> 5) & 3)) & 1 == 0 {
            return false;
        }
        if p & WP_ALL_CONT as u32 != 0 {
            if *need < k_in {
                return false;
            }
            *need -= k_in;
            *allowed = 0xF;
        } else {
            if *need != k_in {
                return false;
            }
            *need = (p >> 3) & 3;
            *allowed = (p >> 7) & 0xF;
        }
        true
    }

    /// `(chars, str kind)` of the decoded text of `ids` (from the small
    /// per-token table alone), or None if it is not valid UTF-8; the gathers
    /// run the same automaton alongside their copies.
    #[inline]
    fn wide_plan(w: &WideDecode, ids: &[u32], skip_special: bool) -> Option<(usize, u32)> {
        let skipm = if skip_special { WM_SPECIAL } else { 0 };
        let (mut chars, mut kind, mut need, mut allowed) = (0usize, 0u32, 0u32, 0xFu32);
        let (mp, nm) = (w.meta.as_ptr(), w.meta.len());
        for (i, &t) in ids.iter().enumerate() {
            if let Some(&pt) = ids.get(i + 32) {
                if (pt as usize) < nm {
                    chunk_table::prefetch(unsafe { mp.add(pt as usize) } as *const u8);
                }
            }
            let Some(&m) = w.meta.get(t as usize) else { continue };
            if m & skipm != 0 {
                continue;
            }
            chars += (m & WM_CHARS) as usize;
            kind = kind.max((m >> WM_KIND_SHIFT) & 3);
            if m & WM_COMPLETE != 0 {
                if need != 0 {
                    return None;
                }
            } else if m & WM_INVALID != 0 || !Self::piece_step(w.piece[t as usize] as u32, &mut need, &mut allowed) {
                return None;
            }
        }
        (need == 0).then_some((chars, kind))
    }

    /// Whether a row looks mostly past Latin-1 (a quarter of its first 32
    /// tokens): such rows copy UCS2 units per token, others gather bytes
    /// (fewer, shorter table entries) and transcode them. Asks the entries
    /// that gathering bytes reads next, so that a short row of bytes needs
    /// no other table.
    #[inline]
    fn wide_first(dt: &[DecodeEntry], ids: &[u32]) -> bool {
        let k = ids.len().min(32);
        let mut wide = 0usize;
        for &t in &ids[..k] {
            if let Some(e) = dt.get(t as usize) {
                wide += ((e.wm >> 8) & 3 >= 2) as usize;
                if wide * 4 >= k {
                    return true;
                }
            }
        }
        false
    }

    /// Decode token `ti`'s bytes (not complete UTF-8) into chars at `put`,
    /// carrying a char split across tokens in `cp` / `need`.
    #[inline(never)]
    fn decode_piece(&self, ti: usize, cp: &mut u32, need: &mut u32, put: impl FnMut(u32)) {
        let (off, len) = self.byte_span[ti];
        utf8_carry(&self.byte_arena[off as usize..off as usize + len as usize], cp, need, put);
    }

    /// The UTF-8 of `ids` into `out` (replacing it), exactly as
    /// `gather_bytes_single_pass_into` without Whisper or space handling, and
    /// `(chars, str kind)` of that text if it is valid UTF-8 (the automaton
    /// of `wide_plan` runs alongside, on per-token counts in `wm`).
    fn gather_utf8_stats(&self, ids: &[u32], skip_special: bool, out: &mut Vec<u8>) -> Option<(usize, u32)> {
        const {
            assert!(DEC_OUTLINE_LEN as u32 & TAIL_LONG != 0);
        }
        let special = if skip_special { (DEC_FLAG_SPECIAL as u32) << 8 } else { 0 };
        let odd = TAIL_WHOLE | TAIL_LONG | special;
        let dt = self.decode_table();
        let (arena, alen) = (self.byte_arena.as_ptr(), self.byte_arena.len());
        let n = ids.len();
        out.clear();
        out.reserve(n * 8 + 64);
        let mut at = DecodeAt { i: 0, o: 0, chars: 0, seen: 0 };
        let (mut need, mut allowed, mut invalid) = (0u32, 0xFu32, false);
        unsafe {
            loop {
                // (inside of a character no token may be complete)
                if need == 0 {
                    copy_whole_utf8(dt, ids, odd, out.as_mut_ptr(), out.capacity() - 16, &mut at);
                }
                if at.i == n {
                    break;
                }
                // a token of another kind, or no room
                let ti = ids[at.i] as usize;
                at.i += 1;
                let Some(e) = dt.get(ti) else { continue };
                let x = e.tail();
                if x & special != 0 {
                    continue;
                }
                at.seen |= x;
                if x & TAIL_WHOLE != 0 {
                    at.chars += (x >> 16 & 0xFF) as usize;
                    invalid |= need != 0;
                } else if !invalid {
                    let (m, piece) = self.wide_meta_of(ti);
                    at.chars += (m & WM_CHARS) as usize;
                    invalid = if m & WM_COMPLETE != 0 {
                        need != 0
                    } else {
                        m & WM_INVALID != 0 || !Self::piece_step(piece as u32, &mut need, &mut allowed)
                    };
                }
                if invalid {
                    need = 0;
                }
                let (src, len) = if x & TAIL_LONG == 0 {
                    (e as *const DecodeEntry as *const u8, (x & 0xFF) as usize)
                } else {
                    let (off, len) = e.outline_span();
                    (arena.add(off), len)
                };
                let o = at.o;
                if o + len + 16 > out.capacity() {
                    out.set_len(o);
                    out.reserve(len + 16 + (n - at.i) * 8);
                }
                let dst = out.as_mut_ptr().add(o);
                if x & TAIL_LONG == 0 || src as usize + len + 16 <= arena as usize + alen {
                    copy16_over(src, dst, len);
                } else {
                    std::ptr::copy_nonoverlapping(src, dst, len);
                }
                at.o = o + len;
            }
            out.set_len(at.o);
        }
        let ones = at.seen >> (16 + DW_KIND_SHIFT) & 7;
        (!invalid && need == 0).then_some((at.chars, ones - (ones >> 1) - (ones >> 2)))
    }

    /// The text of `ids` as UCS2 units into `out` (replacing it), with
    /// `(chars, str kind)`; None if it is not valid UTF-8 or has chars past
    /// U+FFFF (`out` is then unspecified).
    fn gather_ucs2_stats(&self, ids: &[u32], skip_special: bool, out: &mut Vec<u16>) -> Option<(usize, u32)> {
        let special = if skip_special { U2_SPECIAL as u32 } else { 0 };
        let odd = U2_FAST as u32 | special;
        let w = self.wide_decode();
        let n = ids.len();
        out.clear();
        out.reserve(n * 6 + 32);
        let mut at = DecodeAt { i: 0, o: 0, chars: 0, seen: 0 };
        let (mut need, mut allowed, mut cp, mut cneed) = (0u32, 0xFu32, 0u32, 0u32);
        let mut longs = 0;
        unsafe {
            loop {
                if need == 0 {
                    let (to, last) = (out.as_mut_ptr(), out.capacity() - 16);
                    if longs * 32 <= at.i {
                        copy_whole_ucs2::<false>(w, ids, odd | (U2_COUNT & !7) as u32, to, last, &mut at);
                    } else {
                        copy_whole_ucs2::<true>(w, ids, odd | (U2_COUNT & !15) as u32, to, last, &mut at);
                    }
                }
                if at.i == n {
                    break;
                }
                let ti = ids[at.i] as usize;
                at.i += 1;
                let Some(e) = w.e2.get(ti) else { continue };
                let x = e.n as u32;
                if x & special != 0 {
                    continue;
                }
                let (whole, m) = (x & U2_FAST as u32 != 0, w.meta[ti]);
                let k = (m & WM_CHARS) as usize;
                let mut o = at.o;
                if o + k + 16 > out.capacity() {
                    out.set_len(o);
                    out.reserve(k + 16 + (n - at.i) * 6);
                }
                let dst = out.as_mut_ptr();
                if whole {
                    if need != 0 {
                        return None;
                    }
                    let src = if k <= 7 { e.u.as_ptr() } else { w.arena2.as_ptr().add(e.far()) };
                    longs += (8..16).contains(&k) as usize;
                    copy16_over(src as *const u8, dst.add(o) as *mut u8, k * 2);
                    o += k;
                    at.seen |= x;
                } else {
                    let kind = m >> WM_KIND_SHIFT & 3;
                    if m & (WM_COMPLETE | WM_INVALID) != 0 || kind == 3 || !Self::piece_step(w.piece[ti] as u32, &mut need, &mut allowed) {
                        return None;
                    }
                    at.seen |= kind << 12;
                    self.decode_piece(ti, &mut cp, &mut cneed, |c| {
                        *dst.add(o) = c as u16;
                        o += 1;
                    });
                }
                at.o = o;
            }
            if need != 0 {
                return None;
            }
            out.set_len(at.o);
        }
        // (kinds 1 and 2 together are 3)
        Some((at.o, (at.seen >> 12 & 3).min(2)))
    }

    /// Write the ASCII text of `ids` (a `wide_plan` kind-0 row of `chars`
    /// chars) straight into `dst`: 16-byte stores while they fit (their slack
    /// is overwritten by the next token), exact copies at the end.
    unsafe fn gather_ascii_into(&self, ids: &[u32], skip_special: bool, dst: *mut u8, chars: usize) {
        let dt = self.decode_table();
        let (ndt, dtp) = (dt.len(), dt.as_ptr());
        let (arena, alen) = (self.byte_arena.as_ptr(), self.byte_arena.len());
        let n = ids.len();
        let mut o = 0usize;
        for i in 0..n {
            if i + 16 < n {
                let pt = *ids.get_unchecked(i + 16) as usize;
                if pt < ndt {
                    chunk_table::prefetch(dtp.add(pt) as *const u8);
                }
            }
            let ti = *ids.get_unchecked(i) as usize;
            if ti >= ndt {
                continue;
            }
            let e = dtp.add(ti);
            if skip_special && ((*e).flags & DEC_FLAG_SPECIAL) != 0 {
                continue;
            }
            let len = (*e).len;
            if len != DEC_OUTLINE_LEN {
                let k = len as usize;
                if o + 16 <= chars {
                    std::ptr::copy_nonoverlapping(e as *const u8, dst.add(o), 16);
                } else {
                    // the str was sized from `wide_plan`: never write past it
                    assert!(o + k <= chars, "decode: row text changed size");
                    std::ptr::copy_nonoverlapping(e as *const u8, dst.add(o), k);
                }
                o += k;
            } else {
                let (off, l) = (*e).outline_span();
                if o + l + 16 <= chars && off + l + 16 <= alen {
                    copy16_over(arena.add(off), dst.add(o), l);
                } else {
                    assert!(o + l <= chars, "decode: row text changed size");
                    std::ptr::copy_nonoverlapping(arena.add(off), dst.add(o), l);
                }
                o += l;
            }
        }
        assert_eq!(o, chars, "decode: row text changed size");
    }

    /// Write the UCS2 text of `ids` (a `wide_plan` kind-2 row of `chars`
    /// chars) straight into `dst` (stores as in `gather_ascii_into`; chars
    /// split across tokens are decoded from their bytes).
    unsafe fn gather_ucs2_into(&self, ids: &[u32], skip_special: bool, dst: *mut u16, chars: usize) {
        let w = self.wide_decode();
        let (e2, ar, nm) = (w.e2.as_ptr(), w.arena2.as_ptr(), w.e2.len());
        let skipm = if skip_special { U2_SPECIAL } else { 0 };
        let n = ids.len();
        let (mut o, mut cp, mut cneed) = (0usize, 0u32, 0u32);
        for i in 0..n {
            if i + 16 < n {
                let pt = *ids.get_unchecked(i + 16) as usize;
                if pt < nm {
                    chunk_table::prefetch(e2.add(pt) as *const u8);
                }
            }
            let ti = *ids.get_unchecked(i) as usize;
            if ti >= nm {
                continue;
            }
            let e = e2.add(ti);
            let nn = (*e).n;
            if nn & skipm != 0 {
                continue;
            }
            if nn & U2_FAST != 0 {
                let k = (nn & U2_COUNT) as usize;
                if k <= 7 {
                    if o + 8 <= chars {
                        std::ptr::copy_nonoverlapping(e as *const u8, dst.add(o) as *mut u8, 16);
                    } else {
                        assert!(o + k <= chars, "decode: row text changed size");
                        std::ptr::copy_nonoverlapping(e as *const u16, dst.add(o), k);
                    }
                } else {
                    let src = ar.add((*e).u[0] as usize | ((*e).u[1] as usize) << 16);
                    if o + k + 8 <= chars {
                        copy16_over(src as *const u8, dst.add(o) as *mut u8, k * 2);
                    } else {
                        assert!(o + k <= chars, "decode: row text changed size");
                        std::ptr::copy_nonoverlapping(src, dst.add(o), k);
                    }
                }
                o += k;
            } else {
                self.decode_piece(ti, &mut cp, &mut cneed, |c| {
                    assert!(o < chars, "decode: row text changed size");
                    *dst.add(o) = c as u16;
                    o += 1;
                });
            }
        }
        assert_eq!(o, chars, "decode: row text changed size");
    }

    /// Write the decoded text of `ids` (`chars` chars of `str` kind `kind`,
    /// as `wide_plan` found) into the data `data` of a fresh `str`: ASCII
    /// and UCS2 rows straight from the per-token tables, others gathered into
    /// a per-thread scratch buffer and transcoded. Touches no Python state.
    unsafe fn fill_row_text(&self, ids: &[u32], skip_special: bool, kind: u8, chars: usize, data: *mut u8) {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        match kind {
            0 => return self.gather_ascii_into(ids, skip_special, data, chars),
            2 => return self.gather_ucs2_into(ids, skip_special, data as *mut u16, chars),
            _ => {}
        }
        SCRATCH.with_borrow_mut(|b| {
            let st = self.gather_utf8_stats(ids, skip_special, b);
            assert_eq!(st, Some((chars, kind as u32)), "decode: row text changed size");
            utf8_fill_raw(data, b, [127, 255, 0xFFFF, 0x10FFFF][kind as usize]);
            if b.capacity() > 1 << 22 {
                *b = Vec::new();
            }
        })
    }

    /// The `str` of one row, made without the GIL: `decode_slice_to_pystr`
    /// for tokenizers with `wide_ok()`. For a short one only the text, in
    /// `short` (words, so that characters of any width are aligned): CPython's
    /// own allocator for small objects is faster then.
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
    fn raw_text(&self, raw: raw_obj::Raw, ids: &[u32], skip_special: bool, units: &mut Vec<u16>, buf: &mut Vec<u8>, short: &mut Vec<u32>) -> RowText {
        // the empty string and single characters are CPython's shared objects
        let own = |chars: usize, kind: u32| chars > 0 && !(kind == 1 && chars == 1);
        let mut new = |kind: u32, chars: usize, fill: &dyn Fn(*mut u8)| {
            let bytes = chars * [1, 1, 2, 4][kind as usize];
            if bytes < 128 {
                let at = short.len();
                short.resize(at + bytes.div_ceil(4), 0);
                fill(short[at..].as_mut_ptr() as *mut u8);
                return RowText::Short { at: at * 4, chars: chars as u32, kind: kind as u8 };
            }
            // SAFETY: as above
            let (o, text) = unsafe { raw.text(kind as usize, chars) };
            fill(text);
            RowText::Str(o as usize)
        };
        if Self::wide_first(self.decode_table(), ids) && self.wide_ready(ids.len()) {
            if let Some((chars, kind)) = self.gather_ucs2_stats(ids, skip_special, units).filter(|&(c, k)| own(c, k)) {
                // SAFETY: room for `chars` characters
                return new(kind, chars, &|to| unsafe { units_fill_raw(to, units, kind as u8) });
            }
        }
        if let Some((chars, kind)) = self.gather_utf8_stats(ids, skip_special, buf).filter(|&(c, k)| own(c, k)) {
            // SAFETY: as above
            return new(kind, chars, &|to| unsafe { utf8_fill_raw(to, buf, [127, 255, 0xFFFF, 0x10FFFF][kind as usize]) });
        }
        RowText::Bytes(self.odd_row(ids, skip_special, buf))
    }

    /// `list[str]` of `n` rows, made by several threads. `read(r, buf)` gives
    /// the ids of row `r` without the GIL; `Some(None)` if it wrote them to
    /// `buf`. `unread(r)` makes the `str` of a row that it cannot read; `None`
    /// if that is impossible too.
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
    #[allow(clippy::too_many_arguments)]
    fn texts_of_rows<'py, 'r>(
        &self,
        py: Python<'py>,
        raw: raw_obj::Raw,
        n: usize,
        num_threads: usize,
        skip_special: bool,
        weight: impl Fn(usize) -> usize,
        read: impl Fn(usize, &mut Vec<u32>) -> Option<Option<&'r [u32]>> + Sync,
        mut unread: impl FnMut(usize) -> Option<Bound<'py, PyString>>,
    ) -> Option<Bound<'py, PyList>> {
        use pyo3::ffi;
        let _ = self.decode_table();
        let mut rows: Vec<RowText> = Vec::with_capacity(n);
        let to = Slots(rows.as_mut_ptr());
        let shorts: std::sync::Mutex<Vec<Vec<u32>>> = std::sync::Mutex::new(Vec::new());
        self.par_ranges(num_threads, n, weight, |range| {
            Self::with_buffers(|s| {
                let mut short = Vec::new();
                for r in range.clone() {
                    let t = match read(r, &mut s.out) {
                        Some(ids) => self.raw_text(raw, ids.unwrap_or(&s.out), skip_special, &mut s.units, &mut s.utf8, &mut short),
                        None => RowText::Unread,
                    };
                    // SAFETY: within the capacity; row `r` is ours
                    unsafe { to.at(r).write(t) };
                }
                s.out.clear();
                s.trim_decode_buffers();
                if !short.is_empty() {
                    for r in range {
                        // SAFETY: written above; the text stays where it is
                        if let RowText::Short { at, .. } = unsafe { &mut *to.at(r) } {
                            *at += short.as_ptr() as usize;
                        }
                    }
                    shorts.lock().unwrap_or_else(|e| e.into_inner()).push(short);
                }
            })
        });
        // SAFETY: every row was written; each `Str` is a new object that
        // nobody else has; the GIL is held
        unsafe {
            rows.set_len(n);
            let outer = ffi::PyList_New(n as ffi::Py_ssize_t);
            assert!(!outer.is_null(), "list alloc");
            let mut ok = true;
            for (r, t) in rows.into_iter().enumerate() {
                let o = match t {
                    RowText::Str(o) => o as *mut ffi::PyObject,
                    _ if !ok => continue,
                    RowText::Short { at, chars, kind } => {
                        let o = ffi::PyUnicode_New(chars as ffi::Py_ssize_t, [127, 255, 0xFFFF, 0x10FFFF][kind as usize]);
                        assert!(!o.is_null(), "str alloc");
                        std::ptr::copy_nonoverlapping(at as *const u8, ffi::PyUnicode_DATA(o) as *mut u8, chars as usize * [1, 1, 2, 4][kind as usize]);
                        o
                    }
                    RowText::Bytes(b) => bytes_to_pystr(py, &b).into_ptr(),
                    RowText::Unread => match unread(r) {
                        Some(t) => t.into_ptr(),
                        None => {
                            ok = false;
                            continue;
                        }
                    },
                };
                ffi::PyList_SET_ITEM(outer, r as ffi::Py_ssize_t, o);
            }
            let outer = Bound::from_owned_ptr(py, outer);
            ok.then(|| outer.cast_into_unchecked())
        }
    }

    /// `decode_batch` of the `nrows` lists of ints in `lists` in one pass. The
    /// caller keeps the GIL and runs no Python code meanwhile, so nothing can
    /// change the lists or ints: other threads read them directly (no C-API
    /// calls). `None` if this way is closed, or for items that are no token ids.
    #[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
    unsafe fn decode_lists<'py>(&self, py: Python<'py>, lists: *mut pyo3::ffi::PyObject, nrows: usize, num_threads: usize, skip_special: bool) -> Option<Bound<'py, PyList>> {
        use pyo3::ffi;
        let at = lists as usize;
        let row = |r: usize| {
            let l = ffi::PyList_GET_ITEM(at as *mut ffi::PyObject, r as ffi::Py_ssize_t);
            (l, ffi::PyList_GET_SIZE(l) as usize)
        };
        // rows with other ints (big ones, bools, ...): the general reader; not for
        // other objects, as it would run the code of their class
        let unread = |r: usize| {
            let (l, n) = row(r);
            let mut ids: Vec<u32> = Vec::with_capacity(n);
            let ints = (0..n).all(|i| ffi::PyLong_Check(ffi::PyList_GET_ITEM(l, i as ffi::Py_ssize_t)) != 0);
            if !ints || !extract_pylist_u32_into(l, n, ids.as_mut_ptr(), true) {
                ffi::PyErr_Clear();
                return None;
            }
            ids.set_len(n);
            Some(self.decode_slice_to_pystr(py, &ids, skip_special, false, 0.02, 1500, &mut Vec::new()))
        };
        let read = |r: usize, buf: &mut Vec<u32>| {
            let (l, n) = row(r);
            buf.clear();
            buf.reserve(n);
            let ok = extract_pylist_u32_inline_only(l, n, buf.as_mut_ptr());
            if ok {
                buf.set_len(n);
            }
            ok
        };
        self.decode_rows(py, nrows, num_threads, skip_special, |r| row(r).1, read, unread)
    }

    /// `list[str]` of `nrows` rows of about `len(r)` ids. `read(r, buf)` writes
    /// the ids of row `r` to `buf`, on any thread and without the C-API, while
    /// the caller keeps the GIL; it returns false for a row that it cannot read.
    /// `unread(r)` makes the `str` of such a row. `None` if it cannot either, or
    /// if threads cannot make the objects here: then another way is needed.
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
    #[allow(clippy::too_many_arguments)]
    fn decode_rows<'py>(
        &self,
        py: Python<'py>,
        nrows: usize,
        num_threads: usize,
        skip_special: bool,
        len: impl Fn(usize) -> usize,
        read: impl Fn(usize, &mut Vec<u32>) -> bool + Sync,
        mut unread: impl FnMut(usize) -> Option<Bound<'py, PyString>>,
    ) -> Option<Bound<'py, PyList>> {
        if num_threads != 1 {
            let raw = raw_obj::current(py).filter(|_| self.wide_ok())?;
            return self.texts_of_rows(py, raw, nrows, num_threads, skip_special, |r| len(r) * 4, |r, buf| read(r, buf).then_some(None), unread);
        }
        use pyo3::ffi;
        // SAFETY: each slot of the new list gets one owned reference
        unsafe {
            let outer = ffi::PyList_New(nrows as ffi::Py_ssize_t);
            assert!(!outer.is_null(), "list alloc");
            let outer = Bound::from_owned_ptr(py, outer);
            Self::with_buffers(|s| {
                for r in 0..nrows {
                    let t = if read(r, &mut s.out) {
                        self.decode_slice_to_pystr(py, &s.out, skip_special, false, 0.02, 1500, &mut s.utf8)
                    } else {
                        unread(r)?
                    };
                    ffi::PyList_SET_ITEM(outer.as_ptr(), r as ffi::Py_ssize_t, t.into_ptr());
                }
                s.out.clear();
                s.trim_decode_buffers();
                Some(outer.cast_into_unchecked())
            })
        }
    }

    /// How to build the `str` of one decoded row (see `RowPlan`).
    fn plan_row(&self, ids: &[u32], wide: bool, skip_special: bool, ts: bool, time_precision: f64, segment_size: usize) -> RowPlan {
        if wide {
            // one Latin-1 char: CPython's shared single-character string (see `utf8_plan`)
            return match Self::wide_plan(self.wide_decode(), ids, skip_special) {
                Some((chars, kind)) if !(kind == 1 && chars == 1) => RowPlan::Planned { chars, kind: kind as u8 },
                _ => {
                    let mut buf = Vec::new();
                    let _ = self.gather_utf8_stats(ids, skip_special, &mut buf);
                    RowPlan::Bytes { buf: self.odd_row(ids, skip_special, &buf), chars: 0, maxchar: 0 }
                }
            };
        }
        let (buf, ascii) = self.gather_bytes_fast_opts(ids, skip_special, ts, time_precision, segment_size);
        if ascii {
            let chars = buf.len();
            return RowPlan::Bytes { buf, chars, maxchar: 127 };
        }
        match utf8_plan(&buf) {
            Some((chars, maxchar)) => RowPlan::Bytes { buf, chars, maxchar },
            None => RowPlan::Bytes { buf: self.odd_row(ids, skip_special, &buf), chars: 0, maxchar: 0 },
        }
    }

    /// Allocate the `str` for `p` (GIL held): `(object, data to fill)`, data
    /// null when the object is already complete; null object on MemoryError.
    unsafe fn alloc_plan(py: Python<'_>, p: &RowPlan) -> (*mut pyo3::ffi::PyObject, *mut u8) {
        let empty = || (PyString::new(py, "").into_ptr(), std::ptr::null_mut());
        match p {
            RowPlan::Bytes { buf, maxchar: 0, .. } => (bytes_to_pystr(py, buf).into_ptr(), std::ptr::null_mut()),
            RowPlan::Bytes { chars: 0, .. } | RowPlan::Planned { chars: 0, .. } => empty(),
            #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
            RowPlan::Planned { kind, chars } => {
                let o = pyo3::ffi::PyUnicode_New(*chars as pyo3::ffi::Py_ssize_t, [127, 255, 0xFFFF, 0x10FFFF][*kind as usize]);
                (o, if o.is_null() { std::ptr::null_mut() } else { pyo3::ffi::PyUnicode_DATA(o) as *mut u8 })
            }
            #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
            RowPlan::Bytes { chars, maxchar, .. } => {
                let o = pyo3::ffi::PyUnicode_New(*chars as pyo3::ffi::Py_ssize_t, *maxchar);
                (o, if o.is_null() { std::ptr::null_mut() } else { pyo3::ffi::PyUnicode_DATA(o) as *mut u8 })
            }
            #[cfg(any(PyPy, GraalPy, Py_LIMITED_API))]
            RowPlan::Bytes { buf, .. } => (bytes_to_pystr(py, buf).into_ptr(), std::ptr::null_mut()),
            #[cfg(any(PyPy, GraalPy, Py_LIMITED_API))]
            RowPlan::Planned { .. } => unreachable!("wide_ok() is false here"),
        }
    }

    /// Fill a `str` allocated by `alloc_plan` (no Python state touched).
    unsafe fn fill_plan(&self, p: &RowPlan, ids: &[u32], skip_special: bool, data: *mut u8) {
        match p {
            RowPlan::Planned { chars, kind } => self.fill_row_text(ids, skip_special, *kind, *chars, data),
            RowPlan::Bytes { buf, maxchar, .. } => utf8_fill_raw(data, buf, *maxchar),
        }
    }

    /// Single-pass fast decode of `&[u32]` into `buf` (cleared first), returning
    /// `is_ascii` (true iff every emitted byte is `< 0x80`). Halves `DecodeEntry`
    /// L2/L3 cache misses vs two-pass measure+copy by pre-reserving `ids.len()*5+32`
    /// and emitting 16-byte inline SIMD stores directly with 16-ahead prefetching.
    #[inline]
    fn gather_bytes_single_pass_into(
        &self,
        ids: &[u32],
        skip_special: bool,
        buf: &mut Vec<u8>,
    ) -> bool {
        buf.clear();
        let ids = if skip_special
            && self.whisper_sop_id != u32::MAX
            && ids.first() == Some(&self.whisper_sop_id)
        {
            match ids.iter().position(|&t| t == self.whisper_sot_id) {
                Some(pos) => &ids[pos..],
                None => return true,
            }
        } else {
            ids
        };
        let n = ids.len();
        if n == 0 {
            return true;
        }
        let dt = self.decode_table();
        let ndt = dt.len();
        let dtp = dt.as_ptr();
        let arena = self.byte_arena.as_ptr();
        let ts_begin = self.whisper_ts_begin;
        let unfiltered = !skip_special && ts_begin == u32::MAX;

        // Typical LLM token averages ~4 bytes; reserving 5*n + 32 avoids realloc
        // on >99% of inputs while keeping +16 slack for unconditional 16B stores.
        buf.reserve(n.saturating_mul(5).saturating_add(32));
        let mut base = buf.as_mut_ptr();
        let mut dst = base;
        let mut cap_end = unsafe { base.add(buf.capacity()) };
        let mut non_ascii = 0u8;

        #[inline(always)]
        unsafe fn ensure_cap(buf: &mut Vec<u8>, base: &mut *mut u8, dst: &mut *mut u8, cap_end: &mut *mut u8, need: usize, rem_toks: usize) {
            let cur = (*dst).offset_from(*base) as usize;
            buf.set_len(cur);
            buf.reserve(need.saturating_add(rem_toks.saturating_mul(4)).saturating_add(32));
            *base = buf.as_mut_ptr();
            *dst = (*base).add(cur);
            *cap_end = (*base).add(buf.capacity());
        }

        unsafe {
            if unfiltered {
                for i in 0..n {
                    if i + 16 < n {
                        let pt = *ids.get_unchecked(i + 16) as usize;
                        if pt < ndt {
                            chunk_table::prefetch(dtp.add(pt) as *const u8);
                        }
                    }
                    let ti = *ids.get_unchecked(i) as usize;
                    if ti >= ndt {
                        continue;
                    }
                    let e = *dtp.add(ti);
                    non_ascii |= e.flags;
                    if e.len != DEC_OUTLINE_LEN {
                        if dst.add(16) > cap_end {
                            ensure_cap(buf, &mut base, &mut dst, &mut cap_end, 16, n - i);
                        }
                        std::ptr::copy_nonoverlapping(dtp.add(ti) as *const u8, dst, 16);
                        dst = dst.add(e.len as usize);
                    } else {
                        let (off, len) = e.outline_span();
                        if dst.add(len + 16) > cap_end {
                            ensure_cap(buf, &mut base, &mut dst, &mut cap_end, len + 16, n - i);
                        }
                        std::ptr::copy_nonoverlapping(arena.add(off), dst, len);
                        dst = dst.add(len);
                    }
                }
            } else {
                for i in 0..n {
                    if i + 16 < n {
                        let pt = *ids.get_unchecked(i + 16) as usize;
                        if pt < ndt {
                            chunk_table::prefetch(dtp.add(pt) as *const u8);
                        }
                    }
                    let t = *ids.get_unchecked(i);
                    if t >= ts_begin {
                        let len = dst.offset_from(base) as usize;
                        if let Some(at) = unfinished_char(std::slice::from_raw_parts(base, len)) {
                            if dst.add(16) > cap_end {
                                ensure_cap(buf, &mut base, &mut dst, &mut cap_end, 16, n - i);
                            }
                            std::ptr::copy_nonoverlapping("\u{FFFD}".as_ptr(), base.add(at), 3);
                            dst = base.add(at + 3);
                        }
                        continue;
                    }
                    let ti = t as usize;
                    if ti >= ndt {
                        continue;
                    }
                    let e = *dtp.add(ti);
                    if skip_special && (e.flags & DEC_FLAG_SPECIAL) != 0 {
                        continue;
                    }
                    non_ascii |= e.flags;
                    if e.len != DEC_OUTLINE_LEN {
                        if dst.add(16) > cap_end {
                            ensure_cap(buf, &mut base, &mut dst, &mut cap_end, 16, n - i);
                        }
                        std::ptr::copy_nonoverlapping(dtp.add(ti) as *const u8, dst, 16);
                        dst = dst.add(e.len as usize);
                    } else {
                        let (off, len) = e.outline_span();
                        if dst.add(len + 16) > cap_end {
                            ensure_cap(buf, &mut base, &mut dst, &mut cap_end, len + 16, n - i);
                        }
                        std::ptr::copy_nonoverlapping(arena.add(off), dst, len);
                        dst = dst.add(len);
                    }
                }
            }
            buf.set_len(dst.offset_from(base) as usize);
        }
        (non_ascii & DEC_FLAG_NON_ASCII) == 0
    }

    /// Fused single-pass `PyList[int]` -> `buf` decode with 2-stage software
    /// prefetching (Stage 0 prefetches `PyLongObject` 24 ahead; Stage 1 extracts
    /// `u32` + prefetches `DecodeEntry` 12 ahead; Stage 2 copies 16B inline
    /// bytes straight into `buf`). Zero intermediate `Vec<u32>` allocation!
    /// Returns `Some(is_ascii)` on success or `None` if any element is non-u32
    /// (caller clears PyErr and falls back to generic extractor).
    #[inline]
    unsafe fn gather_pylist_fused_into(
        &self,
        list_ptr: *mut pyo3::ffi::PyObject,
        n: usize,
        inline_long: bool,
        skip_special: bool,
        buf: &mut Vec<u8>,
    ) -> Option<bool> {
        use pyo3::ffi;
        buf.clear();
        if n == 0 {
            return Some(true);
        }
        // Fast bail for Whisper `<|startofprev|>` prompt strip (rare; let slice path handle it).
        let ts_begin = self.whisper_ts_begin;
        if skip_special && self.whisper_sop_id != u32::MAX {
            return None;
        }
        let dt = self.decode_table();
        let ndt = dt.len();
        let dtp = dt.as_ptr();
        let arena = self.byte_arena.as_ptr();
        let unfiltered = !skip_special && ts_begin == u32::MAX;

        buf.reserve(n.saturating_mul(5).saturating_add(32));
        let mut base = buf.as_mut_ptr();
        let mut dst = base;
        let mut cap_end = base.add(buf.capacity());
        let mut non_ascii = 0u8;

        #[inline(always)]
        unsafe fn read_one_id(list: *mut ffi::PyObject, n: usize, i: usize, inline_long: bool) -> Option<u32> {
            #[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
            if inline_long {
                let lt = &raw mut ffi::PyLong_Type;
                let item = ffi::PyList_GET_ITEM(list, i as ffi::Py_ssize_t);
                if ffi::Py_TYPE(item) == lt {
                    let tag = *(item as *const usize).add(2) & !4usize;
                    if tag == 8 {
                        return Some(*(item as *const u32).add(6));
                    }
                    if tag == 1 {
                        return Some(0);
                    }
                }
            }
            let _ = inline_long;
            id_of_item(list, n, i)
        }

        #[inline(always)]
        unsafe fn ensure_cap(buf: &mut Vec<u8>, base: &mut *mut u8, dst: &mut *mut u8, cap_end: &mut *mut u8, need: usize, rem_toks: usize) {
            let cur = (*dst).offset_from(*base) as usize;
            buf.set_len(cur);
            buf.reserve(need.saturating_add(rem_toks.saturating_mul(4)).saturating_add(32));
            *base = buf.as_mut_ptr();
            *dst = (*base).add(cur);
            *cap_end = (*base).add(buf.capacity());
        }

        // Split into zero-branch steady-state loop (`0..steady`) + short tail
        // (`steady..n`) and hoist `unfiltered` + `inline_long` outside.
        const RING: usize = 16;
        let mut ring = [0u32; RING];
        let prime = n.min(RING);
        for (j, slot) in ring.iter_mut().enumerate().take(prime) {
            if j + RING < n {
                chunk_table::prefetch(ffi::PyList_GET_ITEM(list_ptr, (j + RING) as ffi::Py_ssize_t) as *const u8);
            }
            let t = read_one_id(list_ptr, n, j, inline_long)?;
            *slot = t;
            if (t as usize) < ndt {
                chunk_table::prefetch(dtp.add(t as usize) as *const u8);
            }
        }

        macro_rules! emit_tok {
            ($t:expr, $rem_toks:expr, $unfilt:expr) => {{
                let t: u32 = $t;
                if !$unfilt && t >= ts_begin {
                    let len = dst.offset_from(base) as usize;
                    if unfinished_char(std::slice::from_raw_parts(base, len)).is_some() {
                        return None; // rare: the slice path knows what to do
                    }
                } else {
                    let ti = t as usize;
                    if ti < ndt {
                        let e = *dtp.add(ti);
                        if $unfilt || !skip_special || (e.flags & DEC_FLAG_SPECIAL) == 0 {
                            non_ascii |= e.flags;
                            if e.len != DEC_OUTLINE_LEN {
                                if dst.add(16) > cap_end {
                                    ensure_cap(buf, &mut base, &mut dst, &mut cap_end, 16, $rem_toks);
                                }
                                std::ptr::copy_nonoverlapping(dtp.add(ti) as *const u8, dst, 16);
                                dst = dst.add(e.len as usize);
                            } else {
                                let (off, len) = e.outline_span();
                                if dst.add(len + 16) > cap_end {
                                    ensure_cap(buf, &mut base, &mut dst, &mut cap_end, len + 16, $rem_toks);
                                }
                                std::ptr::copy_nonoverlapping(arena.add(off), dst, len);
                                dst = dst.add(len);
                            }
                        }
                    }
                }
            }};
        }

        let steady = n.saturating_sub(2 * RING);
        if unfiltered {
            for i in 0..steady {
                let slot = i & (RING - 1);
                let t = *ring.get_unchecked(slot);
                let pf_item = ffi::PyList_GET_ITEM(list_ptr, (i + 2 * RING) as ffi::Py_ssize_t);
                chunk_table::prefetch(pf_item as *const u8);
                let tn = read_one_id(list_ptr, n, i + RING, inline_long)?;
                *ring.get_unchecked_mut(slot) = tn;
                if (tn as usize) < ndt {
                    chunk_table::prefetch(dtp.add(tn as usize) as *const u8);
                }
                emit_tok!(t, n - i, true);
            }
            for i in steady..n {
                let slot = i & (RING - 1);
                let t = *ring.get_unchecked(slot);
                let next_idx = i + RING;
                if next_idx < n {
                    let tn = read_one_id(list_ptr, n, next_idx, inline_long)?;
                    *ring.get_unchecked_mut(slot) = tn;
                    if (tn as usize) < ndt {
                        chunk_table::prefetch(dtp.add(tn as usize) as *const u8);
                    }
                }
                emit_tok!(t, n - i, true);
            }
        } else {
            for i in 0..steady {
                let slot = i & (RING - 1);
                let t = *ring.get_unchecked(slot);
                let pf_item = ffi::PyList_GET_ITEM(list_ptr, (i + 2 * RING) as ffi::Py_ssize_t);
                chunk_table::prefetch(pf_item as *const u8);
                let tn = read_one_id(list_ptr, n, i + RING, inline_long)?;
                *ring.get_unchecked_mut(slot) = tn;
                if (tn as usize) < ndt {
                    chunk_table::prefetch(dtp.add(tn as usize) as *const u8);
                }
                emit_tok!(t, n - i, false);
            }
            for i in steady..n {
                let slot = i & (RING - 1);
                let t = *ring.get_unchecked(slot);
                let next_idx = i + RING;
                if next_idx < n {
                    let tn = read_one_id(list_ptr, n, next_idx, inline_long)?;
                    *ring.get_unchecked_mut(slot) = tn;
                    if (tn as usize) < ndt {
                        chunk_table::prefetch(dtp.add(tn as usize) as *const u8);
                    }
                }
                emit_tok!(t, n - i, false);
            }
        }

        buf.set_len(dst.offset_from(base) as usize);
        Some((non_ascii & DEC_FLAG_NON_ASCII) == 0)
    }

    /// Fast decode of `&[u32]` into `(Vec<u8>, is_ascii)` (already leading-space
    /// stripped) for parallel `decode_batch` workers.
    fn gather_bytes_fast_opts(
        &self,
        ids: &[u32],
        skip_special: bool,
        decode_with_timestamps: bool,
        time_precision: f64,
        segment_size: usize,
    ) -> (Vec<u8>, bool) {
        let mut buf = Vec::new();
        let is_ascii = if decode_with_timestamps && self.whisper_ts_begin != u32::MAX {
            self.gather_bytes_into_opts(ids, skip_special, true, time_precision, segment_size, &mut buf)
        } else {
            self.gather_bytes_single_pass_into(ids, skip_special, &mut buf)
        };
        if self.decode_strip_space && buf.first() == Some(&b' ') {
            buf.remove(0);
        }
        (buf, is_ascii)
    }

    /// The `str` of up to 8 tokens if all are short ASCII text: what
    /// `decode_slice_to_pystr` does for any tokens takes longer to begin.
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
    #[inline(always)]
    fn few_ascii<'py>(&self, py: Python<'py>, ids: &[u32], skip_special: bool) -> Option<Bound<'py, PyString>> {
        const FEW: usize = 8;
        if ids.len() > FEW {
            return None;
        }
        let special = if skip_special { (DEC_FLAG_SPECIAL as u32) << 8 } else { 0 };
        // complete, in the table itself, not special, of `str` kind 0
        let odd = TAIL_WHOLE | TAIL_LONG | special | 7 << (16 + DW_KIND_SHIFT);
        let dt = self.decode_table();
        let mut text = [std::mem::MaybeUninit::<[u8; 16]>::uninit(); FEW];
        let (to, mut o) = (text.as_mut_ptr() as *mut u8, 0);
        for &t in ids {
            let e = dt.get(t as usize)?;
            let x = e.tail();
            if x & odd != TAIL_WHOLE {
                return None;
            }
            // SAFETY: such a token has up to 12 bytes, so there is room for 16
            // more behind up to 7 of them
            unsafe { std::ptr::copy_nonoverlapping(e as *const DecodeEntry as *const u8, to.add(o), 16) };
            o += (x & 0xFF) as usize;
        }
        if o == 0 {
            return None;
        }
        // SAFETY: the GIL is held; `o` bytes of ASCII were written to `text`
        unsafe {
            let s = pyo3::ffi::PyUnicode_New(o as pyo3::ffi::Py_ssize_t, 127);
            if s.is_null() {
                pyo3::ffi::PyErr_Clear();
                return None;
            }
            std::ptr::copy_nonoverlapping(to, pyo3::ffi::PyUnicode_DATA(s) as *mut u8, o);
            Some(Bound::from_owned_ptr(py, s).cast_into_unchecked())
        }
    }

    /// Decode `&[u32]` directly to a Python `str` using a single-pass gather
    /// into reusable `scratch_buf`, then direct `PyUnicode_New(len, 127)` for
    /// pure ASCII (skipping UTF-8 validation) or 1-pass `PyUnicode_DecodeUTF8`.
    #[allow(clippy::too_many_arguments)]
    fn decode_slice_to_pystr<'py>(
        &self,
        py: Python<'py>,
        ids: &[u32],
        skip_special: bool,
        decode_with_timestamps: bool,
        time_precision: f64,
        segment_size: usize,
        scratch_buf: &mut Vec<u8>,
    ) -> Bound<'py, PyString> {
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
        if self.wide_ok() {
            if let Some(s) = self.few_ascii(py, ids, skip_special) {
                return s;
            }
            thread_local! {
                static UNITS: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            let new_str = |chars: usize, maxchar: u32, fill: &dyn Fn(*mut u8)| unsafe {
                let obj = pyo3::ffi::PyUnicode_New(chars as pyo3::ffi::Py_ssize_t, maxchar);
                if obj.is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return None;
                }
                fill(pyo3::ffi::PyUnicode_DATA(obj) as *mut u8);
                Some(Bound::from_owned_ptr(py, obj).cast_into_unchecked::<PyString>())
            };
            if Self::wide_first(self.decode_table(), ids) && self.wide_ready(ids.len()) {
                let done = UNITS.with_borrow_mut(|u| {
                    let r = match self.gather_ucs2_stats(ids, skip_special, u) {
                        Some((chars, kind)) if chars > 0 && !(kind == 1 && chars == 1) => {
                            new_str(chars, [127, 255, 0xFFFF][kind as usize], &|d| unsafe { units_fill_raw(d, u, kind as u8) })
                        }
                        _ => None,
                    };
                    if u.capacity() > 1 << 21 {
                        *u = Vec::new();
                    }
                    r
                });
                if let Some(sv) = done {
                    return sv;
                }
            }
            if let Some((chars, kind)) = self.gather_utf8_stats(ids, skip_special, scratch_buf) {
                if chars > 0 && !(kind == 1 && chars == 1) {
                    let maxchar = [127, 255, 0xFFFF, 0x10FFFF][kind as usize];
                    let buf: &[u8] = scratch_buf;
                    if let Some(sv) = new_str(chars, maxchar, &|d| unsafe { utf8_fill_raw(d, buf, maxchar) }) {
                        return sv;
                    }
                }
            }
            return self.row_to_pystr(py, ids, skip_special, scratch_buf);
        }
        let is_ascii = if decode_with_timestamps && self.whisper_ts_begin != u32::MAX {
            self.gather_bytes_into_opts(ids, skip_special, true, time_precision, segment_size, scratch_buf)
        } else {
            self.gather_bytes_single_pass_into(ids, skip_special, scratch_buf)
        };
        let slice = self.strip_decoded(scratch_buf);
        if is_ascii {
            ascii_bytes_to_pystr(py, slice)
        } else {
            self.row_to_pystr(py, ids, skip_special, slice)
        }
    }

    /// The `str` of a row; `text` are the bytes of its tokens `ids`.
    #[inline]
    fn row_to_pystr<'py>(&self, py: Python<'py>, ids: &[u32], skip_special: bool, text: &[u8]) -> Bound<'py, PyString> {
        valid_to_pystr(py, text).unwrap_or_else(|| replaced_to_pystr(py, &self.odd_row(ids, skip_special, text)))
    }

    /// `text`, the bytes of the tokens `ids`, for a `str`. The one exception:
    /// invalid UTF-8 from a vocabulary with byte tokens (see `byte_runs`).
    #[cold]
    fn odd_row(&self, ids: &[u32], skip_special: bool, text: &[u8]) -> Vec<u8> {
        if !self.byte_fallback || std::str::from_utf8(text).is_ok() {
            return text.to_vec();
        }
        let ids = ids.iter().copied().filter(|&t| !(skip_special && self.special_skip_mask.get(t as usize) == Some(&true)));
        self.strip_decoded(&self.byte_runs(ids)).to_vec()
    }

    /// Whether `t` is one of the byte tokens `<0x00>` ... `<0xFF>` that a
    /// SentencePiece vocabulary has for characters without a token.
    fn is_byte_token(&self, t: u32) -> bool {
        match self.byte_span.get(t as usize) {
            Some(&(at, 1)) if self.byte_fallback => {
                let b = self.byte_arena[at as usize];
                b >= 0x80 || (self.char_ascii[b as usize] != t as i32 && self.sp_rep_id != t as i32)
            }
            _ => false,
        }
    }

    /// The text of tokens of a SentencePiece vocabulary as Hugging Face's
    /// `ByteFallback` decoder writes it: byte tokens in a row are one piece of
    /// text or, if that is not valid UTF-8, one U+FFFD for each of them.
    fn byte_runs(&self, ids: impl Iterator<Item = u32>) -> Vec<u8> {
        fn close(run: &mut Vec<u8>, out: &mut Vec<u8>) {
            if std::str::from_utf8(run).is_ok() {
                out.append(run);
            } else {
                out.extend("\u{FFFD}".bytes().cycle().take(3 * run.len()));
                run.clear();
            }
        }
        let (mut out, mut run) = (Vec::new(), Vec::new());
        for t in ids {
            let Some(&(at, len)) = self.byte_span.get(t as usize) else { continue };
            let bytes = &self.byte_arena[at as usize..(at + len) as usize];
            if self.is_byte_token(t) {
                run.extend_from_slice(bytes);
            } else if len > 0 {
                close(&mut run, &mut out);
                out.extend_from_slice(bytes);
            }
        }
        close(&mut run, &mut out);
        out
    }

    /// Gather the raw bytes for `ids` into `out` (cleared first), supporting
    /// `skip_special` and Whisper prompt stripping / timestamp stripping /
    /// multi-segment timestamp accumulation (`decode_with_timestamps=true`).
    /// Returns `true` iff every emitted byte is guaranteed ASCII (`< 0x80`).
    fn gather_bytes_into_opts(
        &self,
        ids: &[u32],
        skip_special: bool,
        decode_with_timestamps: bool,
        time_precision: f64,
        segment_size: usize,
        out: &mut Vec<u8>,
    ) -> bool {
        out.clear();
        let ts_begin = self.whisper_ts_begin;
        if !skip_special && ts_begin == u32::MAX {
            return self.gather_bytes_single_pass_into(ids, false, out);
        }
        // Whisper `_strip_prompt`: when `skip_special=true` and the sequence begins
        // with `<|startofprev|>`, drop everything before `<|startoftranscript|>`
        // (or yield empty if absent).
        let ids = if skip_special
            && self.whisper_sop_id != u32::MAX
            && ids.first() == Some(&self.whisper_sop_id)
        {
            match ids.iter().position(|&t| t == self.whisper_sot_id) {
                Some(pos) => &ids[pos..],
                None => return true,
            }
        } else {
            ids
        };

        if decode_with_timestamps && ts_begin != u32::MAX {
            // Exact single-pass port of HF `WhisperTokenizerFast._decode_with_timestamps`:
            // accumulate segment rollovers (>30s audio) and rewind consecutive
            // boundary timestamps using 16B inline `DecodeEntry` stores, 16-ahead
            // prefetching, zero-alloc stack `marks`, and pure-ASCII tracking.
            use std::io::Write;
            let n = ids.len();
            if n == 0 {
                return true;
            }
            let dt = self.decode_table();
            let ndt = dt.len();
            let dtp = dt.as_ptr();
            let arena = self.byte_arena.as_ptr();

            out.reserve(n.saturating_mul(5).saturating_add(32));
            let mut base = out.as_mut_ptr();
            let mut dst = base;
            let mut cap_end = unsafe { base.add(out.capacity()) };
            let mut non_ascii = 0u8;

            #[inline(always)]
            unsafe fn ensure_cap(
                out: &mut Vec<u8>,
                base: &mut *mut u8,
                dst: &mut *mut u8,
                cap_end: &mut *mut u8,
                need: usize,
                rem_toks: usize,
            ) {
                let cur = (*dst).offset_from(*base) as usize;
                out.set_len(cur);
                out.reserve(need.saturating_add(rem_toks.saturating_mul(4)).saturating_add(32));
                *base = out.as_mut_ptr();
                *dst = (*base).add(cur);
                *cap_end = (*base).add(out.capacity());
            }

            // Stack-backed mark buffer (zero heap alloc for <= 31 timestamps/transcript).
            let mut marks_arr = [0usize; 64];
            let mut marks_len = 1usize;
            let mut marks_vec: Vec<usize> = Vec::new();
            let push_mark = |val: usize, arr: &mut [usize; 64], mlen: &mut usize, mv: &mut Vec<usize>| {
                if mv.is_empty() {
                    if *mlen < 64 {
                        arr[*mlen] = val;
                        *mlen += 1;
                    } else {
                        mv.reserve(128);
                        mv.extend_from_slice(&arr[..*mlen]);
                        mv.push(val);
                    }
                } else {
                    mv.push(val);
                }
            };

            let mut cur_max_ts = 0.0f64;
            let mut prev_seg_len = 0.0f64;
            let mut penult_ts = 0.0f64;

            unsafe {
                for i in 0..n {
                    if i + 16 < n {
                        let pt = *ids.get_unchecked(i + 16) as usize;
                        if pt < ndt {
                            chunk_table::prefetch(dtp.add(pt) as *const u8);
                        }
                    }
                    let t = *ids.get_unchecked(i);
                    if t >= ts_begin {
                        let ts = (t - ts_begin) as f64 * time_precision;
                        if ts < cur_max_ts {
                            let last_was_single_ending =
                                i >= 2 && !(*ids.get_unchecked(i - 1) >= ts_begin && *ids.get_unchecked(i - 2) >= ts_begin);
                            if last_was_single_ending {
                                prev_seg_len += time_precision * (segment_size as f64);
                            } else {
                                cur_max_ts = penult_ts;
                                prev_seg_len += penult_ts;
                                if marks_vec.is_empty() {
                                    if marks_len >= 2 {
                                        marks_len -= 2;
                                        dst = base.add(marks_arr[marks_len]);
                                    } else {
                                        marks_len = 0;
                                        dst = base;
                                    }
                                } else if marks_vec.len() >= 2 {
                                    let new_len = marks_vec.len() - 2;
                                    let cut = marks_vec[new_len];
                                    marks_vec.truncate(new_len);
                                    dst = base.add(cut);
                                } else {
                                    marks_vec.clear();
                                    dst = base;
                                }
                            }
                        }
                        penult_ts = cur_max_ts;
                        cur_max_ts = ts;
                        let cur_len = dst.offset_from(base) as usize;
                        push_mark(cur_len, &mut marks_arr, &mut marks_len, &mut marks_vec);
                        // Fast fixed-point `<|S.CC|>` formatting for standard 0.02s Whisper
                        // precision (exact match to `format!("<|{:.2}|>", val)` without std::fmt
                        // float Dragonbox overhead); falls back to `write!` for non-standard precisions.
                        let val = ts + prev_seg_len;
                        if time_precision == 0.02 && (0.0..1e9).contains(&val) {
                            if dst.add(24) > cap_end {
                                ensure_cap(out, &mut base, &mut dst, &mut cap_end, 24, n - i);
                            }
                            let cents = (val * 100.0 + 0.5) as u64;
                            let secs = cents / 100;
                            let frac = (cents % 100) as u8;
                            *dst = b'<';
                            *dst.add(1) = b'|';
                            dst = dst.add(2);
                            if secs == 0 {
                                *dst = b'0';
                                dst = dst.add(1);
                            } else {
                                let mut d = [0u8; 12];
                                let mut dn = 0usize;
                                let mut s = secs;
                                while s > 0 {
                                    *d.get_unchecked_mut(dn) = b'0' + (s % 10) as u8;
                                    s /= 10;
                                    dn += 1;
                                }
                                while dn > 0 {
                                    dn -= 1;
                                    *dst = *d.get_unchecked(dn);
                                    dst = dst.add(1);
                                }
                            }
                            *dst = b'.';
                            *dst.add(1) = b'0' + (frac / 10);
                            *dst.add(2) = b'0' + (frac % 10);
                            *dst.add(3) = b'|';
                            *dst.add(4) = b'>';
                            dst = dst.add(5);
                        } else {
                            out.set_len(cur_len);
                            let _ = write!(out, "<|{val:.2}|>");
                            base = out.as_mut_ptr();
                            dst = base.add(out.len());
                            cap_end = base.add(out.capacity());
                        }
                        push_mark(dst.offset_from(base) as usize, &mut marks_arr, &mut marks_len, &mut marks_vec);
                    } else {
                        let ti = t as usize;
                        if ti < ndt {
                            let e = *dtp.add(ti);
                            if skip_special && (e.flags & DEC_FLAG_SPECIAL) != 0 {
                                continue;
                            }
                            non_ascii |= e.flags;
                            if e.len != DEC_OUTLINE_LEN {
                                if dst.add(16) > cap_end {
                                    ensure_cap(out, &mut base, &mut dst, &mut cap_end, 16, n - i);
                                }
                                std::ptr::copy_nonoverlapping(dtp.add(ti) as *const u8, dst, 16);
                                dst = dst.add(e.len as usize);
                            } else {
                                let (off, len) = e.outline_span();
                                if dst.add(len + 16) > cap_end {
                                    ensure_cap(out, &mut base, &mut dst, &mut cap_end, len + 16, n - i);
                                }
                                std::ptr::copy_nonoverlapping(arena.add(off), dst, len);
                                dst = dst.add(len);
                            }
                        }
                    }
                }
                out.set_len(dst.offset_from(base) as usize);
            }
            return (non_ascii & DEC_FLAG_NON_ASCII) == 0;
        }

        self.gather_bytes_single_pass_into(ids, skip_special, out)
    }

    /// SentencePiece decode post-step: strip one leading space (the metaspace
    /// prepend) when the model's decoder declares a `Strip{" "}`.
    #[inline]
    fn strip_decoded<'a>(&self, buf: &'a [u8]) -> &'a [u8] {
        if self.decode_strip_space && buf.first() == Some(&b' ') {
            &buf[1..]
        } else {
            buf
        }
    }

    /// The character-fold table (see `build_char_fold`). Built once this thread
    /// has seen `FOLD_AFTER` non-ASCII BPE misses that are also >= 1 in 9 of its
    /// misses, so mostly-ASCII text never pays the 1-2 ms build; until then (and for
    /// ineligible vocabs) returns None and the caller merges bytes, which gives
    /// the same ids.
    #[inline]
    fn fold_table(&self, s: &mut Scratch) -> Option<&CharFold> {
        const FOLD_AFTER: u32 = 16;
        if self.byte_fallback || self.singleton_eow.is_some() || !self.is_byte_level {
            return None;
        }
        if let Some(f) = self.char_fold.get() {
            return f.as_ref();
        }
        s.fold_seen = s.fold_seen.saturating_add(1);
        // Build only once non-ASCII misses are a real share of this thread's
        // misses (>= 1 in 9): English with curly quotes or the odd accent never
        // pays the 1-2 ms build; Chinese / Cyrillic text reaches it at once.
        if s.fold_seen < FOLD_AFTER || s.fold_seen.saturating_mul(8) < s.fold_ascii {
            if s.fold_ascii >= 1 << 14 {
                // forget old history so a switch to CJK text is noticed
                s.fold_ascii >>= 1;
                s.fold_seen >>= 1;
            }
            return None;
        }
        self.char_fold
            .get_or_init(|| {
                if std::env::var_os("TUETOKEN_NO_FOLD").is_some() {
                    None
                } else {
                    self.build_char_fold()
                }
            })
            .as_ref()
    }

    /// Merge `chunk` with its foldable characters as single symbols, if the
    /// fold table is in use and saves anything; false leaves `s.out` as it was.
    /// Out of line, so the plain miss path in `process_chunk_impl` stays small.
    #[inline(never)]
    fn try_fold(&self, chunk: &[u8], s: &mut Scratch) -> bool {
        let Some(ft) = self.fold_table(s) else { return false };
        if fold_chunk_into(chunk, ft, &self.singleton, &mut s.chunk) == 0 {
            return false;
        }
        self.finish_chunk(s, Merge::Auto);
        true
    }

    /// The cut filter, built once this thread has seen `CUT_AFTER` bytes of
    /// long CJK runs (`len` = this run's): the build is ~10M instructions, so
    /// text with a few such runs (English quoting a Chinese name) never pays
    /// for it, while Chinese or Japanese text gets it within its first 64 KB.
    #[inline]
    fn cut_filter(&self, s: &mut Scratch, len: usize) -> Option<&cut::Cut3> {
        const CUT_AFTER: u32 = 64 << 10;
        if let Some(f) = self.cut.get() {
            return f.as_ref();
        }
        s.cut_seen = s.cut_seen.saturating_add(len as u32);
        if s.cut_seen < CUT_AFTER {
            return None;
        }
        self.cut.get_or_init(|| self.build_cut_filter()).as_ref()
    }

    #[cold]
    #[inline(never)]
    fn build_cut_filter(&self) -> Option<cut::Cut3> {
        if self.byte_fallback
            || self.singleton_eow.is_some()
            || !self.is_byte_level
            || self.raw_merges.is_empty()
            || std::env::var_os("TUETOKEN_NO_CUT").is_some()
        {
            return None;
        }
        Some(cut::Cut3::build(&self.raw_merges, &self.byte_span, &self.byte_arena, self.ignore_merges))
    }

    /// Merge a chunk longer than `MAX_KEY` that no cache answered. A run of
    /// Chinese or Japanese with exact cut points (see `cut`) is encoded piece
    /// by piece through the chunk caches instead: such long runs are almost
    /// never seen twice, but the pieces between their cut points nearly
    /// always. Text whose runs rarely have cut points is re-tried only now and
    /// then.
    #[inline(never)]
    /// True when the cut path encoded the chunk (see `chunk_table::Doorkeeper`).
    fn process_long(&self, bytes: &[u8], pos: usize, end: usize, n: usize, s: &mut Scratch) -> bool {
        debug_assert!(end - pos > chunk_table::MAX_KEY);
        const MAX_MISS: u16 = 192; // try while >= 1/4 of the positions are cuts
        let chunk = &bytes[pos..end];
        // A run of Chinese or Japanese: one of the first three bytes starts a
        // 3-byte character, and the next two characters and the last one are
        // kana or CJK ideographs (lead bytes E3..=E9). Other 3-byte scripts
        // (Devanagari, Thai, Hangul) keep the plain path: in Hindi most
        // positions inside a syllable are spanned, and it measured slower.
        let cjk = |b: u8| (0xE3..=0xE9).contains(&b);
        let off = chunk[..3].iter().position(|&b| b & 0xF0 == 0xE0);
        if let Some(off) = off.filter(|&o| cjk(chunk[o + 3]) && cjk(chunk[o + 6]) && cjk(chunk[chunk.len() - 3])) {
            // The whole-chunk vocabulary shortcut comes first.
            if self.ignore_merges {
                if let Some(&id) = self.ignore_lookup.as_ref().and_then(|m| m.get(chunk)) {
                    s.out.push(id);
                    return false;
                }
            }
            s.cut_probe = s.cut_probe.wrapping_add(1);
            if s.cut_miss <= MAX_MISS || s.cut_probe & 63 == 0 {
                if let Some(cf) = self.cut_filter(s, end - pos) {
                    let (done, nb, nc) = self.emit_cut3(cf, bytes, pos, end, n, off, s);
                    if nb != 0 {
                        s.cut_miss = ((s.cut_miss as u32 * 7 + 256 * (nb - nc) / nb) / 8) as u16;
                    }
                    if done {
                        return true;
                    }
                }
            }
        }
        self.process_chunk(chunk, s, Merge::Auto);
        false
    }

    /// Encode `bytes[pos..end]` (a run of 3-byte characters from offset
    /// `off`) through its cut points. Returns (emitted, positions tested, cuts
    /// found); nothing is emitted without a cut. Pass 1 tests every third
    /// position (branch-free collection of the cuts); pass 2 hashes each
    /// multi-character piece and prefetches its learned-table slot; pass 3
    /// emits the pieces in order: one character from the filter's
    /// per-character table, a longer piece from the learned table.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_cut3(&self, cf: &cut::Cut3, bytes: &[u8], pos: usize, end: usize, n: usize, off: usize, s: &mut Scratch) -> (bool, u32, u32) {
        let buf = &bytes[..n];
        let len = end - pos;
        s.cuts.clear();
        s.cuts.reserve(len / 3 + 2);
        let cp = s.cuts.as_mut_ptr();
        let mut nc = 0usize;
        let first = pos + off + 3;
        let mut p = first;
        while p + 3 <= end {
            let win = if p + 5 <= n {
                // SAFETY: p - 3 + 8 <= n == buf.len().
                u64::from_le(unsafe { (buf.as_ptr().add(p - 3) as *const u64).read_unaligned() })
            } else {
                buf[p - 3..p + 3].iter().rev().fold(0u64, |x, &v| x << 8 | v as u64)
            };
            let c = cf.is_cut_win(buf, p, win);
            // SAFETY: at most len / 3 positions are tested; room for len / 3 + 2.
            unsafe { *cp.add(nc) = (p - pos) as u32 };
            nc += c as usize;
            p += 3;
        }
        let nb = ((p - first) / 3) as u32;
        if nc == 0 {
            return (false, nb, 0);
        }
        // SAFETY: nc <= nb <= len / 3, so slot nc is in the reservation.
        unsafe {
            *cp.add(nc) = len as u32;
            s.cuts.set_len(nc + 1);
        }
        let view = self.learned.view();
        s.piece_keys.clear();
        let mut a = 0usize;
        for i in 0..nc + 1 {
            let e = s.cuts[i] as usize;
            let plen = e - a;
            if plen != 3 && plen <= chunk_table::MAX_KEY {
                let (lo, hi) = chunk_table::pack_at(buf, pos + a, plen);
                let addr = view.slot_addr(chunk_table::hash(lo, hi));
                chunk_table::prefetch(addr as *const u8);
                s.piece_keys.push((lo, hi, addr));
            }
            a = e;
        }
        s.out.reserve(len / 2 + 8);
        let (mut a, mut j) = (0usize, 0usize);
        for i in 0..nc + 1 {
            let e = s.cuts[i] as usize;
            let (pa, pe, plen) = (pos + a, pos + e, e - a);
            a = e;
            if plen == 3 {
                let w = if pa + 4 <= n {
                    // SAFETY: pa + 4 <= n == buf.len().
                    u32::from_le(unsafe { (buf.as_ptr().add(pa) as *const u32).read_unaligned() })
                } else {
                    buf[pa] as u32 | (buf[pa + 1] as u32) << 8 | (buf[pa + 2] as u32) << 16
                };
                if cut::is_char3(w) {
                    let ci = cut::char_index(w);
                    let t = cf.char_tok(ci);
                    if t.wrapping_sub(1) < cut::CHAR_MULTI - 1 {
                        s.out.push(t - 1);
                        continue;
                    }
                    let st = s.out.len();
                    self.merge_chunk(&bytes[pa..pe], s, Merge::Auto);
                    if t == 0 {
                        cf.set_char_tok(ci, if s.out.len() == st + 1 { s.out[st] + 1 } else { cut::CHAR_MULTI });
                    }
                    continue;
                }
            }
            if plen > chunk_table::MAX_KEY {
                self.merge_chunk(&bytes[pa..pe], s, Merge::Auto);
                continue;
            }
            let st = s.out.len();
            if plen == 3 {
                self.emit_chunk_impl::<true>(bytes, pa, pe, n, s);
            } else {
                let (lo, hi, addr) = s.piece_keys[j];
                j += 1;
                if s.out.capacity() - st < 8 {
                    s.out.reserve(len - a + 8);
                }
                // SAFETY: room for 8 tokens at st; the view's table stays alive.
                match unsafe { view.emit_inline_at(lo, hi, addr, s.out.as_mut_ptr().add(st)) } {
                    chunk_table::InlineHit::Hit(t) => unsafe { s.out.set_len(st + t) },
                    chunk_table::InlineHit::Empty => self.emit_chunk_fresh(&bytes[pa..pe], lo, hi, s),
                    chunk_table::InlineHit::Spilled => self.emit_chunk_impl::<true>(bytes, pa, pe, n, s),
                }
            }
            // Under `ignore_merges` a cached single token may be the whole-chunk
            // shortcut's answer; a piece takes it only if the merge agrees.
            if let Some(se) = cf.self_enc() {
                if s.out.len() == st + 1 {
                    let t = s.out[st];
                    if !cut::self_encodes(se, t, || self.token_merges_to_self(t, s)) {
                        s.out.truncate(st);
                        self.merge_chunk(&bytes[pa..pe], s, Merge::Auto);
                    }
                }
            }
        }
        (true, nb, nc as u32)
    }

    /// Does token `t`'s own byte string merge back to just `t`?
    fn token_merges_to_self(&self, t: u32, s: &mut Scratch) -> bool {
        let Some(&(off, len)) = self.byte_span.get(t as usize) else { return false };
        let st = s.out.len();
        self.merge_chunk(&self.byte_arena[off as usize..(off + len) as usize], s, Merge::Auto);
        let ok = s.out.len() == st + 1 && s.out[st] == t;
        s.out.truncate(st);
        ok
    }

    /// Character folding (exact for ANY merge table, monotonic or not).
    ///
    /// For a 2/3-byte UTF-8 character `C` whose byte singletons BPE-merge (alone)
    /// into ONE token `T`, let `R` be the highest rank among C's internal merges.
    /// While `C` is unfinished it always has an internal pair of rank `<= R`
    /// pending, so a merge joining one of its pieces to a neighbour can only fire
    /// first if its rank is `<= R` ("dangerous"); likewise a merge involving `T`.
    /// Folding `C` to `T` at one position is exact when no dangerous neighbour can
    /// exist there: every left neighbour `X` of a dangerous `(X, piece|T)` merge must
    /// end with the byte just before `C`, every right neighbour `Y` of a dangerous
    /// `(piece|T, Y)` merge must start with the byte just after it. We keep, per
    /// character, the set of such last bytes (`left`) and first bytes (`right`) and
    /// fold only where the actual neighbouring bytes are outside them (a chunk edge
    /// has no neighbour). Then both runs apply the same merges outside `C`, `C`
    /// completes to `T` before anything can touch it, and they emit the same ids.
    fn build_char_fold(&self) -> Option<CharFold> {
        if self.raw_merges.is_empty() {
            return None;
        }
        // The proof indexes merges by rank: require MergeMap ranks == raw_merges order.
        let rank_ok = |r: u32, a: u32, b: u32| -> bool {
            self.raw_merges
                .get(r as usize)
                .map_or(false, |&(x, y, t)| x == a && y == b && t == self.map.target(r))
        };
        // Phase 1: every character that merges alone into one token T, with its
        // highest internal rank R and its boundary pieces (+T itself).
        struct Cand {
            cp: u32,
            tok: u32,
            r_max: u32,
            left: [u32; 3],  // right-hand side of a dangerous (X, piece) merge
            right: [u32; 3], // left-hand side of a dangerous (piece, Y) merge
        }
        let mut cands: Vec<Cand> = Vec::new();
        // Only a character whose bytes ARE a vocab token can merge into one token:
        // enumerate the 2/3-byte single-character tokens instead of all codepoints.
        let mut seen = vec![0u64; 0x10000 / 64];
        let mut cps: Vec<u32> = Vec::new();
        for &(off, len) in &self.byte_span {
            if len != 2 && len != 3 {
                continue;
            }
            let tb = &self.byte_arena[off as usize..(off + len) as usize];
            let Ok(st) = std::str::from_utf8(tb) else { continue };
            let mut it = st.chars();
            let (Some(ch), None) = (it.next(), it.next()) else { continue };
            let cp = ch as u32;
            if cp < 0x80 || cp >= 0x10000 || (seen[(cp >> 6) as usize] >> (cp & 63)) & 1 != 0 {
                continue;
            }
            seen[(cp >> 6) as usize] |= 1u64 << (cp & 63);
            cps.push(cp);
        }
        let mut buf = [0u8; 4];
        for cp in cps {
            let Some(ch) = char::from_u32(cp) else { continue };
            let bytes = ch.encode_utf8(&mut buf).as_bytes();
            let mut t = [0u32; 3];
            let mut ok = true;
            for (i, &b) in bytes.iter().enumerate() {
                let s = self.singleton[b as usize];
                if s < 0 {
                    ok = false;
                    break;
                }
                t[i] = s as u32;
            }
            if !ok {
                continue;
            }
            let c = if bytes.len() == 2 {
                let r = self.map.lookup_rank(t[0], t[1]);
                if r == u32::MAX {
                    continue;
                }
                if !rank_ok(r, t[0], t[1]) {
                    return None;
                }
                let tok = self.map.target(r);
                Cand { cp, tok, r_max: r, left: [t[0], tok, tok], right: [t[1], tok, tok] }
            } else {
                let r01 = self.map.lookup_rank(t[0], t[1]);
                let r12 = self.map.lookup_rank(t[1], t[2]);
                if r01 == u32::MAX && r12 == u32::MAX {
                    continue;
                }
                if r01 <= r12 {
                    let a = self.map.target(r01);
                    let rf = self.map.lookup_rank(a, t[2]);
                    if rf == u32::MAX {
                        continue;
                    }
                    if !rank_ok(r01, t[0], t[1]) || !rank_ok(rf, a, t[2]) {
                        return None;
                    }
                    let tok = self.map.target(rf);
                    Cand { cp, tok, r_max: r01.max(rf), left: [t[0], a, tok], right: [t[2], tok, tok] }
                } else {
                    let b = self.map.target(r12);
                    let rf = self.map.lookup_rank(t[0], b);
                    if rf == u32::MAX {
                        continue;
                    }
                    if !rank_ok(r12, t[1], t[2]) || !rank_ok(rf, t[0], b) {
                        return None;
                    }
                    let tok = self.map.target(rf);
                    Cand { cp, tok, r_max: r12.max(rf), left: [t[0], tok, tok], right: [t[2], b, tok] }
                }
            };
            cands.push(c);
        }
        if cands.is_empty() {
            return None;
        }
        // Phase 2: ONE rank-ordered pass over the merges. For each piece we need,
        // record its cumulative neighbour-byte mask each time it grows (at most
        // 256 records per piece): `as_right[p]` = last bytes of X in (X, p),
        // `as_left[p]` = first bytes of Y in (p, Y).
        let ntok = self.byte_span.len().max(self.vocab_size);
        const NONE: u32 = u32::MAX;
        let mut slot_r = vec![NONE; ntok]; // piece -> index into recs_r
        let mut slot_l = vec![NONE; ntok];
        let mut recs_r: Vec<Vec<(u32, [u64; 4])>> = Vec::new();
        let mut recs_l: Vec<Vec<(u32, [u64; 4])>> = Vec::new();
        // per piece: only merges up to the highest R of any character using it matter
        let mut lim_r: Vec<u32> = Vec::new();
        let mut lim_l: Vec<u32> = Vec::new();
        let mut r_top = 0u32;
        for c in &cands {
            r_top = r_top.max(c.r_max);
            for &p in &c.left {
                if (p as usize) < ntok {
                    if slot_r[p as usize] == NONE {
                        slot_r[p as usize] = recs_r.len() as u32;
                        recs_r.push(Vec::new());
                        lim_r.push(0);
                    }
                    let si = slot_r[p as usize] as usize;
                    lim_r[si] = lim_r[si].max(c.r_max);
                }
            }
            for &p in &c.right {
                if (p as usize) < ntok {
                    if slot_l[p as usize] == NONE {
                        slot_l[p as usize] = recs_l.len() as u32;
                        recs_l.push(Vec::new());
                        lim_l.push(0);
                    }
                    let si = slot_l[p as usize] as usize;
                    lim_l[si] = lim_l[si].max(c.r_max);
                }
            }
        }
        let edge = |t: u32, last: bool| -> Option<u8> {
            let &(off, len) = self.byte_span.get(t as usize)?;
            if len == 0 {
                return None;
            }
            Some(self.byte_arena[(off + if last { len - 1 } else { 0 }) as usize])
        };
        let mut cur_r = vec![[0u64; 4]; recs_r.len()];
        let mut cur_l = vec![[0u64; 4]; recs_l.len()];
        // L1-resident membership bitsets in front of the slot arrays.
        let mut need_r = vec![0u64; ntok / 64 + 1];
        let mut need_l = vec![0u64; ntok / 64 + 1];
        for (t, &si) in slot_r.iter().enumerate() {
            if si != NONE {
                need_r[t >> 6] |= 1u64 << (t & 63);
            }
        }
        for (t, &si) in slot_l.iter().enumerate() {
            if si != NONE {
                need_l[t >> 6] |= 1u64 << (t & 63);
            }
        }
        let has = |bs: &[u64], t: u32| -> bool {
            bs.get((t >> 6) as usize).map_or(false, |w| (w >> (t & 63)) & 1 != 0)
        };
        let n_scan = (r_top as usize + 1).min(self.raw_merges.len());
        for (r, &(a, b, _)) in self.raw_merges[..n_scan].iter().enumerate() {
            let r = r as u32;
            let (hr, hl) = (has(&need_r, b), has(&need_l, a));
            if !(hr | hl) {
                continue;
            }
            if let Some(&si) = slot_r.get(b as usize).filter(|_| hr) {
                if si != NONE && r <= lim_r[si as usize] {
                    let si = si as usize;
                    // an unknown neighbour byte poisons the piece (never folds)
                    let lb = edge(a, true);
                    let m = &mut cur_r[si];
                    let before = *m;
                    match lb {
                        Some(x) => m[(x >> 6) as usize] |= 1u64 << (x & 63),
                        None => *m = [u64::MAX; 4],
                    }
                    if *m != before {
                        recs_r[si].push((r, *m));
                    }
                }
            }
            if let Some(&si) = slot_l.get(a as usize).filter(|_| hl) {
                if si != NONE && r <= lim_l[si as usize] {
                    let si = si as usize;
                    let fb = edge(b, false);
                    let m = &mut cur_l[si];
                    let before = *m;
                    match fb {
                        Some(x) => m[(x >> 6) as usize] |= 1u64 << (x & 63),
                        None => *m = [u64::MAX; 4],
                    }
                    if *m != before {
                        recs_l[si].push((r, *m));
                    }
                }
            }
        }
        // mask of all merges of rank <= r_max (last record with rank <= r_max)
        let upto = |recs: &[(u32, [u64; 4])], r_max: u32| -> [u64; 4] {
            let k = recs.partition_point(|&(r, _)| r <= r_max);
            if k == 0 { [0; 4] } else { recs[k - 1].1 }
        };
        // Phase 3: per-character masks (deduplicated) + the table.
        let mut masks: Vec<[u64; 8]> = Vec::new();
        let mut mask_ix: FxHashMap<[u64; 8], u32> = FxHashMap::default();
        let mut table = vec![u64::MAX; 0x10000].into_boxed_slice();
        let mut folded = 0usize;
        for c in &cands {
            if (c.tok as usize) >= ntok {
                continue;
            }
            let mut m = [0u64; 8]; // [0..4) left last-bytes, [4..8) right first-bytes
            for &p in &c.left {
                let x = upto(&recs_r[slot_r[p as usize] as usize], c.r_max);
                for i in 0..4 {
                    m[i] |= x[i];
                }
            }
            for &p in &c.right {
                let x = upto(&recs_l[slot_l[p as usize] as usize], c.r_max);
                for i in 0..4 {
                    m[4 + i] |= x[i];
                }
            }
            if m[..4] == [u64::MAX; 4] && m[4..] == [u64::MAX; 4] {
                continue; // can never fold anywhere
            }
            let id = match mask_ix.get(&m) {
                Some(&i) => i,
                None => {
                    let i = masks.len() as u32;
                    masks.push(m);
                    mask_ix.insert(m, i);
                    i
                }
            };
            table[c.cp as usize] = (c.tok as u64) | ((id as u64) << 32);
            folded += 1;
        }
        if std::env::var_os("TUETOKEN_FOLD_DEBUG").is_some() {
            eprintln!("tuetoken: char fold: {folded} characters, {} neighbour masks", masks.len());
        }
        if folded == 0 {
            None
        } else {
            Some(CharFold { table, masks: masks.into_boxed_slice() })
        }
    }

    /// Run BPE merges over the initial tokens in `s.chunk` into `s.out`.
    #[inline]
    fn finish_chunk(&self, s: &mut Scratch, mode: Merge) {
        if s.chunk.is_empty() {
            return;
        }
        // Explicit streaming parity-test path (built lazily on demand).
        if mode == Merge::Stream && !self.byte_fallback && self.monotonic {
            let st = self
                .stream
                .get_or_init(|| bpe::StreamTables::new(&self.raw_merges, self.vocab_size));
            st.merge_into(&s.chunk, &mut s.out, &mut s.state, &mut s.todo);
            return;
        }
        // For chunks > 64 tokens (or non-monotonic vocabs), use our O(n log n)
        // zero-lookup-pop canonical heap merger (20-100x faster than StreamTables'
        // `next_token1_dest` chain walk on long runs and exact for all vocabs).
        if !self.monotonic || s.chunk.len() > 64 {
            bpe::merge_canonical(&mut s.chunk, &self.map, &mut s.canon);
            s.out.extend_from_slice(&s.chunk);
            return;
        }
        let ok = bpe::merge(&mut s.chunk, &self.map, &mut s.ranks, &mut s.ntok,
                            &mut s.src, &mut s.nrank);
        debug_assert!(ok, "monotonic vocab hit a rank inversion");
        let _ = ok;
        s.out.extend_from_slice(&s.chunk);
    }

    /// Emit one pre-token chunk: byte_fallback (char lookup) or byte-level.
    #[inline]
    fn emit(&self, chunk: &[u8], s: &mut Scratch, mode: Merge) {
        let n = chunk.len();
        if mode == Merge::Auto
            && n.wrapping_sub(1) < chunk_table::MAX_KEY
            && (self.sp_fast_meta == SpFastMeta::None || !chunk.contains(&b' '))
        {
            let (lo, hi) = chunk_table::pack(chunk);
            if let Some(t) = self.chunk_table.get(lo, hi) {
                s.out.push(t);
                return;
            }
            if s.dyn_cache.owned_by(self.uid) {
                if let Some(ts) = s.dyn_cache.get(lo, hi) {
                    s.out.extend_from_slice(ts); // disjoint field borrows
                    return;
                }
                let start = s.out.len();
                if self.byte_fallback {
                    self.process_chunk_bf(chunk, s, mode);
                } else {
                    self.process_chunk(chunk, s, mode);
                }
                let (out, dc) = (&s.out, &mut s.dyn_cache);
                dc.put(lo, hi, &out[start..]);
                return;
            }
        }
        if self.byte_fallback {
            self.process_chunk_bf(chunk, s, mode);
        } else {
            self.process_chunk(chunk, s, mode);
        }
    }

    /// ByteLevel chunk: each byte -> its singleton token, then merge.
    #[inline]
    fn process_chunk(&self, chunk: &[u8], s: &mut Scratch, mode: Merge) {
        self.process_chunk_impl::<false>(chunk, s, mode);
    }

    /// `CHECKED_SHORT == true`: caller already confirmed `chunk.len() <= MAX_KEY`
    /// missed `self.chunk_table` (avoids redundant `chunk_table` re-lookup under
    /// `ignore_merges: true`).
    #[inline]
    fn process_chunk_impl<const CHECKED_SHORT: bool>(&self, chunk: &[u8], s: &mut Scratch, mode: Merge) {
        if chunk.is_empty() {
            return;
        }
        if self.ignore_merges {
            if !CHECKED_SHORT
                && !self.byte_fallback
                && self.singleton_eow.is_none()
                && chunk.len() <= chunk_table::MAX_KEY
            {
                let (lo, hi) = chunk_table::pack(chunk);
                if let Some(id) = self.chunk_table.get(lo, hi) {
                    s.out.push(id);
                    return;
                }
            } else if (!CHECKED_SHORT || chunk.len() > chunk_table::MAX_KEY)
                && self.ignore_lookup.is_some()
            {
                if let Some(&id) = self.ignore_lookup.as_ref().unwrap().get(chunk) {
                    s.out.push(id);
                    return;
                }
            }
        }
        self.merge_chunk(chunk, s, mode);
    }

    /// The plain merge of `chunk`, without the whole-chunk vocabulary
    /// shortcut of `ignore_merges` models.
    #[inline(always)]
    fn merge_chunk(&self, chunk: &[u8], s: &mut Scratch, mode: Merge) {
        if chunk.is_empty() {
            return;
        }
        // Character folding: a chunk with foldable multi-byte characters enters
        // BPE with each of them as one symbol (2-3x fewer symbols for CJK). On
        // English/Cyrillic it measured neutral, on Chinese +45-76% cold 1-thread.
        if mode == Merge::Auto {
            if has_non_ascii(chunk) {
                if self.try_fold(chunk, s) {
                    return;
                }
            } else if self.char_fold.get().is_none() {
                s.fold_ascii = s.fold_ascii.saturating_add(1);
            }
        }
        if self.byte_fast && mode != Merge::Stream && chunk.len() <= 64 {
            bpe::merge_bytes_into(chunk, &self.singleton_u32, &self.map, &mut s.out);
            return;
        }
        s.chunk.clear();
        if let Some(eow) = &self.singleton_eow {
            let last = chunk.len() - 1;
            for &b in &chunk[..last] {
                let t = self.singleton[b as usize];
                if t >= 0 {
                    s.chunk.push(t as u32);
                }
            }
            let b = chunk[last] as usize;
            let t = if eow[b] >= 0 { eow[b] } else { self.singleton[b] };
            if t >= 0 {
                s.chunk.push(t as u32);
            }
        } else {
            for &b in chunk {
                let t = self.singleton[b as usize];
                if t >= 0 {
                    s.chunk.push(t as u32);
                }
            }
        }
        self.finish_chunk(s, mode);
    }

    /// byte_fallback chunk: each codepoint -> its char token, else its UTF-8
    /// bytes -> `<0xXX>` byte tokens; then merge. Mirrors the C engine exactly.
    #[inline]
    fn process_chunk_bf(&self, chunk: &[u8], s: &mut Scratch, mode: Merge) {
        s.chunk.clear();
        let n = chunk.len();
        let mut i = 0usize;
        while i < n {
            let (cp, cl) = unicode::decode(chunk, i);
            let tid = if cp < 128 {
                self.char_ascii[cp as usize]
            } else {
                self.char_map.get(&cp).map(|&x| x as i32).unwrap_or(-1)
            };
            if tid >= 0 {
                s.chunk.push(tid as u32);
            } else {
                let end = (i + cl).min(n);
                for &b in &chunk[i..end] {
                    let t = self.singleton[b as usize];
                    if t >= 0 {
                        s.chunk.push(t as u32);
                    }
                }
            }
            i += cl;
        }
        self.finish_chunk(s, mode);
    }

    /// Direct SentencePiece chunk BPE using 1-byte `' '` as a lossless surrogate
    /// for 3-byte `'▁'` (zero UTF-8 expansion, zero `char_map` lookup for `'▁'`).
    #[inline]
    fn process_chunk_sp_direct(&self, chunk: &[u8], s: &mut Scratch) {
        s.chunk.clear();
        let n = chunk.len();
        let mut i = 0usize;
        while i < n {
            // SAFETY: `i < n`.
            let b = unsafe { *chunk.get_unchecked(i) };
            if b < 128 {
                let tid = if b == b' ' {
                    self.sp_rep_id
                } else {
                    unsafe { *self.char_ascii.get_unchecked(b as usize) }
                };
                if tid >= 0 {
                    s.chunk.push(tid as u32);
                } else if b == b' ' {
                    for &eb in "\u{2581}".as_bytes() {
                        let t = self.singleton[eb as usize];
                        if t >= 0 {
                            s.chunk.push(t as u32);
                        }
                    }
                } else {
                    let t = self.singleton[b as usize];
                    if t >= 0 {
                        s.chunk.push(t as u32);
                    }
                }
                i += 1;
            } else {
                let (cp, cl) = unicode::decode(chunk, i);
                let tid = self.char_map.get(&cp).map(|&x| x as i32).unwrap_or(-1);
                if tid >= 0 {
                    s.chunk.push(tid as u32);
                } else {
                    let end = (i + cl).min(n);
                    for &eb in &chunk[i..end] {
                        let t = self.singleton[eb as usize];
                        if t >= 0 {
                            s.chunk.push(t as u32);
                        }
                    }
                }
                i += cl;
            }
        }
        self.finish_chunk(s, Merge::Auto);
    }

    /// Cold-miss resolver for SentencePiece `<= 15B` space-surrogate chunks:
    /// runs `process_chunk_sp_direct` directly (avoiding a 12+ MB static `ChunkTable`
    /// that would thrash L2) and learns into `self.learned` / `self.spill`.
    #[inline(never)]
    fn emit_sp_chunk_fresh(&self, chunk: &[u8], lo: u64, hi: u64, s: &mut Scratch) {
        let h = chunk_table::hash(lo, hi);
        let st = s.out.len();
        self.process_chunk_sp_direct(chunk, s);
        let toks = &s.out[st..];
        if !self.learned.put_6(lo, hi, h, toks) {
            self.spill.put(chunk, toks);
            self.learned.put_spilled(lo, hi, h);
        }
    }

    /// Cold-miss resolver for SentencePiece `16..=31B` chunks via `SharedLongTable`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_sp_long_at(
        &self,
        bytes: &[u8],
        pos: usize,
        end: usize,
        lp: u64,
        lh: u64,
        lview: chunk_table::LongView<'_>,
        s: &mut Scratch,
    ) {
        let len = end - pos;
        let lk = chunk_table::pack32_at(bytes, pos, len);
        match unsafe { lview.get_into_at(lk, lp, &mut s.out) } {
            chunk_table::LongHit::Hit => return,
            chunk_table::LongHit::Empty => {
                if !lview.is_current(&self.long_table)
                    && self.long_table.get_into(lk, lh, &mut s.out) == chunk_table::LongHit::Hit
                {
                    return;
                }
                let key = &bytes[pos..end];
                let st = s.out.len();
                self.process_chunk_sp_direct(key, s);
                let toks = &s.out[st..];
                if !self.long_table.put(lk, lh, toks) {
                    let sh = chunk_table::hash_bytes(key);
                    let _ = self.spill.put_h(key, sh, toks);
                    s.long_cache.put_h(self.uid, key, sh, toks);
                }
                return;
            }
            chunk_table::LongHit::Spilled => {}
        }
        self.emit_sp_chunk_slice(&bytes[pos..end], s);
    }

    /// Single-chunk SentencePiece fast resolver (`ChunkTable` + `SharedTable` +
    /// `SharedLongTable` + `SpillMap`) for chunks with 1-byte space surrogate.
    #[inline]
    fn emit_sp_chunk_slice(&self, chunk: &[u8], s: &mut Scratch) {
        let len = chunk.len();
        if len == 0 {
            return;
        }
        if len <= chunk_table::MAX_KEY {
            let (lo, hi) = chunk_table::pack(chunk);
            let h = chunk_table::hash(lo, hi);
            if let Some((toks, cnt)) = self.learned.get_6(lo, hi, h) {
                if cnt != chunk_table::SPILLED {
                    s.out.extend_from_slice(&toks[..cnt]);
                    return;
                }
                let sh = chunk_table::hash_bytes(chunk);
                if self.spill.get_into_h(chunk, sh, &mut s.out) {
                    return;
                }
            }
            let st = s.out.len();
            self.process_chunk_sp_direct(chunk, s);
            let toks = &s.out[st..];
            if !self.learned.put_6(lo, hi, h, toks) {
                self.spill.put(chunk, toks);
                self.learned.put_spilled(lo, hi, h);
            }
            return;
        }
        if len <= chunk_table::MAX_LONG_KEY {
            let lk = chunk_table::pack32_at(chunk, 0, len);
            let lh = chunk_table::hash32(lk);
            if self.long_table.get_into(lk, lh, &mut s.out) == chunk_table::LongHit::Hit {
                return;
            }
            let sh = chunk_table::hash_bytes(chunk);
            if let Some(ts) = s.long_cache.get_h(self.uid, chunk, sh) {
                s.out.extend_from_slice(ts);
                return;
            }
            if self.spill.get_into_h(chunk, sh, &mut s.out) {
                return;
            }
            let st = s.out.len();
            self.process_chunk_sp_direct(chunk, s);
            let toks = &s.out[st..];
            if !self.long_table.put(lk, lh, toks) {
                let _ = self.spill.put_h(chunk, sh, toks);
                s.long_cache.put_h(self.uid, chunk, sh, toks);
            }
            return;
        }
        let sh = chunk_table::hash_bytes(chunk);
        if let Some(ts) = s.long_cache.get_h(self.uid, chunk, sh) {
            s.out.extend_from_slice(ts);
            return;
        }
        if self.spill.get_into_h(chunk, sh, &mut s.out) {
            return;
        }
        let st = s.out.len();
        self.process_chunk_sp_direct(chunk, s);
        let (out, lc) = (&s.out, &mut s.long_cache);
        lc.put_h(self.uid, chunk, sh, &out[st..]);
        let _ = self.spill.put_h(chunk, sh, &out[st..]);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn flush_recs_sp(
        &self,
        bytes: &[u8],
        base_rp: *const PipeRec,
        len: usize,
        ends: &[u32],
        first_a: usize,
        s: &mut Scratch,
        view: chunk_table::View<'_, 3>,
        lview: chunk_table::LongView<'_>,
    ) {
        s.out.reserve(6 * len + 16);
        let mut base_out = s.out.as_mut_ptr();
        let mut wp = unsafe { base_out.add(s.out.len()) };
        let mut rp = base_rp;
        let end_rp = unsafe { base_rp.add(len) };
        while rp < end_rp {
            #[cfg(target_arch = "x86_64")]
            {
                let pf = unsafe { (*rp.add(X86_PF_DIST)).p };
                chunk_table::prefetch(pf as *const u8);
            }
            let r = unsafe { *rp };
            let empty_slot = if r.p != 0 {
                match unsafe { view.emit_inline_at(r.lo, r.hi, r.p, wp) } {
                    chunk_table::InlineHit::Hit(c) => {
                        wp = unsafe { wp.add(c) };
                        rp = unsafe { rp.add(1) };
                        continue;
                    }
                    chunk_table::InlineHit::Empty => true,
                    chunk_table::InlineHit::Spilled => false,
                }
            } else {
                false
            };
            let k = unsafe { rp.offset_from(base_rp) as usize };
            let w = unsafe { wp.offset_from(base_out) as usize };
            unsafe { s.out.set_len(w) };
            let a = if k == 0 { first_a } else { ends[k - 1] as usize };
            let e = ends[k] as usize;
            if empty_slot {
                self.emit_sp_chunk_fresh(&bytes[a..e], r.lo, r.hi, s);
            } else if r.p == 0 && r.lo != 0 {
                self.emit_sp_long_at(bytes, a, e, r.lo, r.hi, lview, s);
            } else {
                self.emit_sp_chunk_slice(&bytes[a..e], s);
            }
            s.out.reserve(6 * (len - k) + 16);
            base_out = s.out.as_mut_ptr();
            wp = unsafe { base_out.add(s.out.len()) };
            rp = unsafe { rp.add(1) };
        }
        unsafe { s.out.set_len(wp.offset_from(base_out) as usize) };
    }

    /// Find the next proven-exact SentencePiece chunk end starting at `pos`:
    /// skips leading `' '` run, then scans to the first `' '` whose preceding byte
    /// is NOT in `cross` (so rare cross-space merges like Gemma-3 `">▁</"` stay intact).
    #[inline(always)]
    fn next_sp_end(bytes: &[u8], pos: usize, cross: &[u64; 4], has_cross: bool) -> usize {
        let n = bytes.len();
        let mut q = pos;
        while q < n && unsafe { *bytes.get_unchecked(q) } == b' ' {
            q += 1;
        }
        if !has_cross {
            return if q < n {
                match memchr::memchr(b' ', &bytes[q..]) {
                    Some(rel) => q + rel,
                    None => n,
                }
            } else {
                n
            };
        }
        loop {
            if q >= n {
                return n;
            }
            match memchr::memchr(b' ', &bytes[q..]) {
                Some(rel) => {
                    let p = q + rel;
                    let prev = unsafe { *bytes.get_unchecked(p - 1) } as usize;
                    if ((cross[prev >> 6] >> (prev & 63)) & 1) == 0 {
                        return p;
                    }
                    q = p + 1;
                    while q < n && unsafe { *bytes.get_unchecked(q) } == b' ' {
                        q += 1;
                    }
                }
                None => return n,
            }
        }
    }

    /// Zero-allocation SIMD-chunked, `SharedTable`-pipelined SentencePiece encoder.
    /// Clean spans containing no literal `'▁'` run through the full SIMD pipeline;
    /// rare literal `'▁'` words are isolated to their exact surrounding safe space
    /// boundaries and routed to the exact normalizer/metaspace fallback so one
    /// literal `'▁'` in a 5 MB corpus never degrades the entire document.
    fn encode_sp_fast(&self, text: &str, prepend: bool, is_doc_start: bool, s: &mut Scratch) -> bool {
        if text.is_empty() {
            return true;
        }
        let bytes = text.as_bytes();
        let Some(first_u) = memchr::memmem::find(bytes, "\u{2581}".as_bytes()) else {
            return self.encode_sp_fast_clean(bytes, prepend, is_doc_start, s);
        };
        let n = bytes.len();
        let cross = &self.sp_cross_prev;
        let is_safe_split = |p: usize| -> bool {
            if p == 0 || p >= n || bytes[p] != b' ' {
                return false;
            }
            let prev = bytes[p - 1];
            prev < 0x80 && prev != b' ' && ((cross[(prev as usize) >> 6] >> (prev & 63)) & 1) == 0
        };
        let mut start = 0usize;
        let mut cur_u = first_u;
        loop {
            // Walk back from `cur_u` to the nearest proven-safe `' '` boundary > `start`.
            let mut safe_a = start;
            let mut search_end = cur_u;
            while search_end > start {
                match memchr::memrchr(b' ', &bytes[start..search_end]) {
                    Some(rel) => {
                        let p = start + rel;
                        if p > start && is_safe_split(p) {
                            safe_a = p;
                            break;
                        }
                        search_end = p;
                    }
                    None => break,
                }
            }
            if safe_a > start {
                self.encode_sp_fast_clean(
                    &bytes[start..safe_a],
                    prepend && start == 0,
                    is_doc_start && start == 0,
                    s,
                );
            }
            // Walk forward past `cur_u + 3` to the nearest proven-safe `' '` boundary,
            // merging any adjacent literal `'▁'`s within the same fallback window.
            let mut scan = cur_u + 3;
            let safe_b = loop {
                let cand = match memchr::memchr(b' ', &bytes[scan..]) {
                    Some(rel) => {
                        let p = scan + rel;
                        if is_safe_split(p) {
                            p
                        } else {
                            scan = p + 1;
                            continue;
                        }
                    }
                    None => n,
                };
                if let Some(rel_u) = memchr::memmem::find(&bytes[cur_u + 3..cand], "\u{2581}".as_bytes()) {
                    cur_u = cur_u + 3 + rel_u;
                    scan = cur_u + 3;
                    continue;
                }
                break cand;
            };
            let sub = &text[safe_a..safe_b];
            if safe_a == 0 && is_doc_start {
                let norm = self.normalize(sub);
                self.encode_into_norm(norm.as_ref(), Merge::Auto, prepend, s);
            } else {
                match self.sp_fast_meta {
                    SpFastMeta::NormPrependAlways | SpFastMeta::NormNoPrepend => {
                        let replaced = sub.replace(' ', "\u{2581}");
                        self.encode_into_norm(&replaced, Merge::Auto, false, s);
                    }
                    SpFastMeta::Metaspace { .. } => {
                        self.encode_into_norm(sub, Merge::Auto, false, s);
                    }
                    SpFastMeta::None => return false,
                }
            }
            start = safe_b;
            if start >= n {
                break;
            }
            match memchr::memmem::find(&bytes[start..], "\u{2581}".as_bytes()) {
                Some(rel) => cur_u = start + rel,
                None => {
                    self.encode_sp_fast_clean(&bytes[start..], false, false, s);
                    break;
                }
            }
        }
        true
    }

    /// SIMD-chunked SentencePiece fast path for a `'▁'`-free byte slice.
    fn encode_sp_fast_clean(&self, bytes: &[u8], prepend: bool, is_doc_start: bool, s: &mut Scratch) -> bool {
        let n = bytes.len();
        if n == 0 {
            return true;
        }
        let need_prepend = match self.sp_fast_meta {
            SpFastMeta::NormPrependAlways => is_doc_start,
            SpFastMeta::NormNoPrepend => false,
            SpFastMeta::Metaspace { prepend_scheme } => {
                let allow = match prepend_scheme {
                    1 => is_doc_start,
                    2 => is_doc_start && prepend,
                    _ => false,
                };
                allow && bytes[0] != b' '
            }
            SpFastMeta::None => return false,
        };
        let cross = &self.sp_cross_prev;
        let has_cross = self.sp_has_cross;

        // Chunk 0: `' '* non-' '*` starting at 0 (preserving any cross-space prev bytes),
        // with optional virtual leading `' '`.
        let e0 = Self::next_sp_end(bytes, 0, cross, has_cross);
        if need_prepend {
            if e0 < 63 {
                let mut stack = [0u8; 64];
                stack[0] = b' ';
                stack[1..1 + e0].copy_from_slice(&bytes[..e0]);
                self.emit_sp_chunk_slice(&stack[..1 + e0], s);
            } else {
                let mut v = Vec::with_capacity(1 + e0);
                v.push(b' ');
                v.extend_from_slice(&bytes[..e0]);
                self.emit_sp_chunk_slice(&v, s);
            }
        } else {
            self.emit_sp_chunk_slice(&bytes[..e0], s);
        }

        let mut pos = e0;
        if pos >= n {
            return true;
        }

        // Remaining chunks all start with `b' '` inside `bytes` (100% zero-copy!).
        if n - pos >= 1024 && n <= u32::MAX as usize {
            const CAP: usize = 256;
            let mut ends = [0u32; CAP];
            let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); CAP + X86_PF_DIST];
            while pos < n {
                let first_a = pos;
                let mut k = 0usize;
                while pos < n && k < CAP {
                    let next = Self::next_sp_end(bytes, pos + 1, cross, has_cross);
                    ends[k] = next as u32;
                    k += 1;
                    pos = next;
                }
                let view = self.learned.view();
                let lview = self.long_table.view();
                Self::fill_recs(bytes, &ends, 0, k, first_a, buf.as_mut_ptr(), view, lview);
                Self::prime_pipe_prefetch(&mut buf, k);
                self.flush_recs_sp(bytes, buf.as_ptr() as *const PipeRec, k, &ends[..k], first_a, s, view, lview);
            }
        } else {
            while pos < n {
                let start = pos;
                let next = Self::next_sp_end(bytes, pos + 1, cross, has_cross);
                self.emit_sp_chunk_slice(&bytes[start..next], s);
                pos = next;
            }
        }
        true
    }

    /// Apply the model's composable normalizer pipeline (`Cow::Borrowed` when
    /// identity or already normalized).
    #[inline]
    fn normalize<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
        self.normalizer.apply(text)
    }

    /// Split metaspace text on `rep` boundaries (`rep* non-rep*`) and emit each.
    /// Used only when load-time verification proved no merge crosses `(non-rep | rep)`.
    fn encode_meta_char(&self, meta: &str, rep: char, s: &mut Scratch, mode: Merge) {
        let b = meta.as_bytes();
        let n = b.len();
        let mut rbuf = [0u8; 4];
        let rb = rep.encode_utf8(&mut rbuf).as_bytes();
        let rl = rb.len();
        let is_ms = |p: usize| p + rl <= n && &b[p..p + rl] == rb;
        let mut pos = 0usize;
        while pos < n {
            let start = pos;
            while is_ms(pos) {
                pos += rl; // leading rep run
            }
            if pos > start && pos >= n {
                self.emit(&b[start..pos], s, mode);
                break;
            }
            while pos < n {
                if is_ms(pos) {
                    if pos == start {
                        pos += rl;
                        continue;
                    }
                    break;
                }
                let c = b[pos];
                pos += if c < 0x80 { 1 } else if c < 0xE0 { 2 } else if c < 0xF0 { 3 } else { 4 };
                if pos > n {
                    pos = n;
                }
            }
            if pos == start {
                pos = (start + 1).min(n);
            }
            self.emit(&b[start..pos], s, mode);
        }
    }

    /// Fast path: hand-written state machine produces chunk boundaries.
    #[inline]
    fn encode_bytes(&self, bytes: &[u8], s: &mut Scratch, mode: Merge) {
        if mode == Merge::Auto {
            self.encode_range(bytes, 0, bytes.len(), s);
            return;
        }
        let n = bytes.len();
        let mut pos = 0usize;
        while pos < n {
            let end = pretok::next_chunk_end(self.kind, bytes, pos);
            self.emit(&bytes[pos..end], s, mode);
            pos = end;
        }
    }

    /// Use the vector pipeline (`engine.rs`)?
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn wide_on() -> bool {
        #[cfg(test)]
        if perf::NO_WIDE.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        Self::avx512_ok()
    }

    /// Hot loop over `bytes[start..stop]` (Merge::Auto). `stop` must be a chunk
    /// boundary of the full-buffer scan; scanning always sees the WHOLE buffer, so
    /// look-ahead rules (`\s+(?!\S)`) behave exactly as in an unsplit encode.
    #[inline]
    fn encode_range(&self, bytes: &[u8], start: usize, stop: usize, s: &mut Scratch) {
        // Below this many bytes the chunks are looked up one by one: on ARM the
        // batch set-up of the pipeline costs more than its prefetches save. On
        // x86-64 it is ahead from the first bytes on.
        const PIPE_MIN_BYTES: usize = if cfg!(target_arch = "x86_64") { 1 } else { 1024 };
        let n = bytes.len();
        // 64-byte block scanner (identical boundaries, see blockscan.rs).
        #[cfg(test)]
        let pipe = !perf::NO_PIPE.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        let pipe = true;
        #[cfg(target_arch = "x86_64")]
        if pipe && stop - start >= WIDE_MIN_BYTES && n <= u32::MAX as usize && Self::wide_on() {
            self.encode_range_wide(bytes, start, stop, s);
            return;
        }
        if pipe && stop - start >= PIPE_MIN_BYTES {
            const CAP: usize = 256;
            #[cfg(test)]
            let batched = !perf::NO_SCAN.load(std::sync::atomic::Ordering::Relaxed);
            #[cfg(not(test))]
            let batched = true;
            if batched && n <= u32::MAX as usize {
                let mut ends = [0u32; CAP + blockscan::SCAN_SLACK];
                let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); CAP + blockscan::SCAN_SLACK + X86_PF_DIST];
                let mut scan = blockscan::Scan::new(start);
                let mut a = start;
                loop {
                    let k = scan.fill(self.kind, bytes, stop, &mut ends, 0, CAP);
                    if k == 0 {
                        break;
                    }
                    let view = self.learned.view();
                    let lview = self.long_table.view();
                    let bufp = buf.as_mut_ptr();
                    let first_a = a;
                    a = Self::fill_recs(bytes, &ends, 0, k, a, bufp, view, lview);
                    Self::prime_pipe_prefetch(&mut buf, k);
                    self.flush_recs(bytes, n, buf.as_ptr() as *const PipeRec, k, &ends[..k], first_a, s, view, lview);
                }
                return;
            }
            let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); CAP + blockscan::SCAN_SLACK];
            let mut spans = [(0usize, 0usize); CAP + blockscan::SCAN_SLACK];
            let mut cnt = 0usize;
            let mut bview = self.learned.view();
            let bp = bytes.as_ptr();
            blockscan::chunks_batched(self.kind, bytes, start, stop, |first, ends| {
                if cnt == 0 {
                    bview = self.learned.view();
                }
                let view = bview;
                let mut c = cnt;
                let mut a = first;
                let bufp = buf.as_mut_ptr();
                let (n, bp) = (n, bp);
                for &e in ends {
                    let len = e - a;
                    let v = if len.wrapping_sub(1) < chunk_table::MAX_KEY && a + 16 <= n {
                        let (lo, hi) = unsafe { chunk_table::pack_wide(bp.add(a), len) };
                        let p = view.slot_addr(chunk_table::hash(lo, hi));
                        chunk_table::prefetch(p as *const u8);
                        PipeRec { lo, hi, p }
                    } else {
                        PipeRec { lo: 0, hi: 0, p: 0 }
                    };
                    unsafe { (*bufp.add(c)).write(v) };
                    spans[c] = (a, e);
                    c += 1;
                    a = e;
                }
                cnt = c;
                if cnt >= CAP {
                    let sl = unsafe { &*(&buf[..cnt] as *const _ as *const [PipeRec]) };
                    self.flush_recs_spans(bytes, n, sl, &spans[..cnt], s, bview);
                    cnt = 0;
                }
            });
            let sl = unsafe { &*(&buf[..cnt] as *const _ as *const [PipeRec]) };
            self.flush_recs_spans(bytes, n, sl, &spans[..cnt], s, bview);
            return;
        }
        blockscan::chunks_batched(self.kind, bytes, start, stop, |first, ends| {
            let mut a = first;
            for &e in ends {
                self.emit_chunk(bytes, a, e, n, s);
                a = e;
            }
        });
    }

    /// Out-of-line prefetch builder for `> 15B` chunks: prefetches the
    /// `SharedLongTable` 64-byte slot 256 chunks ahead (storing `(lp, h)` in
    /// the unused `(lo, hi)` fields of `PipeRec { p: 0 }`) instead of polluting
    /// L1 with a bogus `SharedTable` prefetch.
    #[cold]
    #[inline(never)]
    fn fill_rec_long(
        bytes: &[u8],
        a: usize,
        len: usize,
        lview: chunk_table::LongView<'_>,
    ) -> PipeRec {
        if (16..=chunk_table::MAX_LONG_KEY).contains(&len) && lview.is_valid() {
            let lk = chunk_table::pack32_at(bytes, a, len);
            let lh = chunk_table::hash32(lk);
            let lp = lview.slot_addr(lh);
            chunk_table::prefetch(lp as *const u8);
            PipeRec { lo: lp, hi: lh, p: 0 }
        } else {
            PipeRec { lo: 0, hi: 0, p: 0 }
        }
    }

    /// On x86_64 (32 KiB L1d / 24 LFBs), issuing 256 back-to-back `prefetcht0`s in
    /// `fill_recs` saturates LFBs and evicts earlier prefetched lines before Phase 2
    /// consumes them. Instead, write only the `.p` field of `buf[total..total + X86_PF_DIST]`
    /// with an L1-hot dummy address (halving tail padding stores), prime the first
    /// `X86_PF_DIST` slots, and prefetch `rp + X86_PF_DIST` in steady state during
    /// Phase 2. On ARM64 (Apple M4 Max 128 KiB L1d), `fill_recs` batch prefetching
    /// fits in L1d without eviction, so `X86_PF_DIST = 0`.
    #[inline(always)]
    fn prime_pipe_prefetch(buf: &mut [std::mem::MaybeUninit<PipeRec>], total: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            debug_assert!(total + X86_PF_DIST <= buf.len());
            let dummy_p = buf.as_ptr() as u64;
            let tail = unsafe { buf.as_mut_ptr().add(total) as *mut PipeRec };
            for j in 0..X86_PF_DIST {
                unsafe { std::ptr::addr_of_mut!((*tail.add(j)).p).write(dummy_p) };
            }
            let p0 = buf.as_ptr() as *const PipeRec;
            for j in 0..total.min(X86_PF_DIST) {
                let p = unsafe { (*p0.add(j)).p };
                if p != 0 {
                    chunk_table::prefetch(p as *const u8);
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (buf, total);
        }
    }

    /// Cold tail loop of `fill_recs` for the last 16 bytes of a document.
    #[inline(never)]
    fn fill_recs_tail(
        bytes: &[u8],
        ends: &[u32],
        mut a: usize,
        mut out: *mut std::mem::MaybeUninit<PipeRec>,
        view: chunk_table::View<'_, 3>,
        lview: chunk_table::LongView<'_>,
    ) -> usize {
        for &e_u32 in ends {
            let e = e_u32 as usize;
            let len = e - a;
            let v = if len.wrapping_sub(1) < chunk_table::MAX_KEY {
                let (klo, khi) = chunk_table::pack_at(bytes, a, len);
                let p = view.slot_addr(chunk_table::hash(klo, khi));
                #[cfg(not(target_arch = "x86_64"))]
                chunk_table::prefetch(p as *const u8);
                PipeRec { lo: klo, hi: khi, p }
            } else {
                Self::fill_rec_long(bytes, a, len, lview)
            };
            unsafe { (*out).write(v) };
            out = unsafe { out.add(1) };
            a = e;
        }
        a
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn fill_rec_long_cold(
        cold: &(&[u8], chunk_table::LongView<'_>),
        a: usize,
        len: usize,
    ) -> PipeRec {
        Self::fill_rec_long(cold.0, a, len, cold.1)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn fill_recs_bmi2(
        bp: *const u8,
        mut ep: *const u32,
        end_ep: *const u32,
        mut a: usize,
        mut out: *mut std::mem::MaybeUninit<PipeRec>,
        vbase: u64,
        vshift: u32,
        cold: &(&[u8], chunk_table::LongView<'_>),
    ) -> usize {
        while ep < end_ep {
            let e = *ep as usize;
            let len = e - a;
            if len.wrapping_sub(1) < chunk_table::MAX_KEY {
                let (klo, khi) = chunk_table::pack_wide_bmi2(bp.add(a), len);
                let h = chunk_table::hash(klo, khi);
                let p = vbase.wrapping_add((h >> vshift) << 5);
                (*out).write(PipeRec { lo: klo, hi: khi, p });
            } else {
                let v = Self::fill_rec_long_cold(cold, a, len);
                (*out).write(v);
            }
            out = out.add(1);
            ep = ep.add(1);
            a = e;
        }
        a
    }

    /// Phase 1 records for chunk ends `ends[lo..hi]` (the first chunk starts at
    /// `a`): key, home-slot address (prefetched on ARM64) per chunk; returns the
    /// last end. Straight-line wide loads for `<= 15B` chunks; `16..=31B` chunks
    /// prefetch their `SharedLongTable` 64B slot out-of-line.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn fill_recs(
        bytes: &[u8],
        ends: &[u32],
        lo: usize,
        hi: usize,
        a: usize,
        bufp: *mut std::mem::MaybeUninit<PipeRec>,
        view: chunk_table::View<'_, 3>,
        lview: chunk_table::LongView<'_>,
    ) -> usize {
        let sl = &ends[lo..hi];
        let out = unsafe { bufp.add(lo) };
        let n = bytes.len();
        let mut j = sl.len();
        while j > 0 && sl[j - 1] as usize + 16 > n {
            j -= 1;
        }
        let a = if j > 0 {
            let head = &sl[..j];
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2_bmi1() {
                    let cold = (bytes, lview);
                    let ep = head.as_ptr();
                    unsafe {
                        Self::fill_recs_bmi2(
                            bytes.as_ptr(),
                            ep,
                            ep.add(head.len()),
                            a,
                            out,
                            view.base_addr(),
                            view.shift(),
                            &cold,
                        )
                    }
                } else {
                    Self::fill_recs_generic(bytes, head, a, out, view, &lview)
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                Self::fill_recs_generic(bytes, head, a, out, view, &lview)
            }
        } else {
            a
        };
        if j < sl.len() {
            Self::fill_recs_tail(bytes, &sl[j..], a, unsafe { out.add(j) }, view, lview)
        } else {
            a
        }
    }

    #[inline(never)]
    fn fill_recs_generic(
        bytes: &[u8],
        ends: &[u32],
        mut a: usize,
        mut out: *mut std::mem::MaybeUninit<PipeRec>,
        view: chunk_table::View<'_, 3>,
        lview: &chunk_table::LongView<'_>,
    ) -> usize {
        let bp = bytes.as_ptr();
        for &e_u32 in ends {
            let e = e_u32 as usize;
            let len = e - a;
            if len.wrapping_sub(1) < chunk_table::MAX_KEY {
                let (klo, khi) = unsafe { chunk_table::pack_wide(bp.add(a), len) };
                let p = view.slot_addr(chunk_table::hash(klo, khi));
                #[cfg(not(target_arch = "x86_64"))]
                chunk_table::prefetch(p as *const u8);
                unsafe { (*out).write(PipeRec { lo: klo, hi: khi, p }) };
            } else {
                let v = Self::fill_rec_long(bytes, a, len, *lview);
                unsafe { (*out).write(v) };
            }
            out = unsafe { out.add(1) };
            a = e;
        }
        a
    }

    /// Whether batch items take the plain byte-level path (`encode_bytes` ->
    /// `encode_range`), so `encode_items_piped` applies.
    #[inline]
    fn items_pipe_ok(&self) -> bool {
        #[cfg(test)]
        {
            if perf::NO_PIPE.load(std::sync::atomic::Ordering::Relaxed) || perf::NO_SCAN.load(std::sync::atomic::Ordering::Relaxed) {
                return false;
            }
        }
        self.fast_pretok == FastPretok::BlockScan
    }

    /// Phase 2 of the pipeline for records of one buffer `bytes` (len `n`).
    /// `ends` has the same length as `buf` and `first_a` is the start offset of
    /// `buf[0]`; neither is touched on the 99%+ inline hit path.
    /// Uses pointer-only loop induction (`rp`, `end_rp`, `wp`) so zero `k` or
    /// `dst`-base stack reloads remain in the hot hit path.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn flush_recs(
        &self,
        bytes: &[u8],
        n: usize,
        base_rp: *const PipeRec,
        len: usize,
        ends: &[u32],
        first_a: usize,
        s: &mut Scratch,
        view: chunk_table::View<'_, 3>,
        lview: chunk_table::LongView<'_>,
    ) {
        s.out.reserve(6 * len + 16);
        let mut base_out = s.out.as_mut_ptr();
        let mut wp = unsafe { base_out.add(s.out.len()) };
        let mut rp = base_rp;
        let end_rp = unsafe { base_rp.add(len) };
        while rp < end_rp {
            #[cfg(target_arch = "x86_64")]
            {
                let pf = unsafe { (*rp.add(X86_PF_DIST)).p };
                chunk_table::prefetch(pf as *const u8);
            }
            let r = unsafe { *rp };
            let empty_slot = if r.p != 0 {
                // SAFETY: capacity >= current_len + 6 * remaining entries (reserved).
                match unsafe { view.emit_inline_at(r.lo, r.hi, r.p, wp) } {
                    chunk_table::InlineHit::Hit(c) => {
                        wp = unsafe { wp.add(c) };
                        rp = unsafe { rp.add(1) };
                        continue;
                    }
                    chunk_table::InlineHit::Empty => true,
                    chunk_table::InlineHit::Spilled => false,
                }
            } else {
                false
            };
            let k = unsafe { rp.offset_from(base_rp) as usize };
            let w = unsafe { wp.offset_from(base_out) as usize };
            // SAFETY: [0, w) initialized.
            unsafe { s.out.set_len(w) };
            let a = if k == 0 { first_a } else { ends[k - 1] as usize };
            let e = ends[k] as usize;
            if empty_slot {
                self.emit_chunk_fresh(&bytes[a..e], r.lo, r.hi, s);
            } else if r.p == 0 && r.lo != 0 {
                self.emit_long_at(bytes, a, e, n, r.lo, r.hi, lview, s);
            } else {
                self.emit_chunk_cold(bytes, a, e, n, s);
            }
            s.out.reserve(6 * (len - k) + 16);
            base_out = s.out.as_mut_ptr();
            wp = unsafe { base_out.add(s.out.len()) };
            rp = unsafe { rp.add(1) };
        }
        // SAFETY: [0, wp - base_out) initialized.
        unsafe { s.out.set_len(wp.offset_from(base_out) as usize) };
    }

    /// Zero-write Phase 2 token counter for `count_tokens*` paths: probes
    /// `view.count_inline_at` in registers with zero writes to `s.out` on hits.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn flush_recs_count(
        &self,
        bytes: &[u8],
        n: usize,
        base_rp: *const PipeRec,
        len: usize,
        ends: &[u32],
        first_a: usize,
        s: &mut Scratch,
        view: chunk_table::View<'_, 3>,
        lview: chunk_table::LongView<'_>,
    ) -> usize {
        let mut total = 0usize;
        let mut rp = base_rp;
        let end_rp = unsafe { base_rp.add(len) };
        while rp < end_rp {
            #[cfg(target_arch = "x86_64")]
            {
                let pf = unsafe { (*rp.add(X86_PF_DIST)).p };
                chunk_table::prefetch(pf as *const u8);
            }
            let r = unsafe { *rp };
            let empty_slot = if r.p != 0 {
                match unsafe { view.count_inline_at(r.lo, r.hi, r.p) } {
                    chunk_table::InlineHit::Hit(c) => {
                        total += c;
                        rp = unsafe { rp.add(1) };
                        continue;
                    }
                    chunk_table::InlineHit::Empty => true,
                    chunk_table::InlineHit::Spilled => false,
                }
            } else {
                false
            };
            let k = unsafe { rp.offset_from(base_rp) as usize };
            let a = if k == 0 { first_a } else { ends[k - 1] as usize };
            let e = ends[k] as usize;
            s.out.clear();
            if empty_slot {
                self.emit_chunk_fresh(&bytes[a..e], r.lo, r.hi, s);
            } else if r.p == 0 && r.lo != 0 {
                self.emit_long_at(bytes, a, e, n, r.lo, r.hi, lview, s);
            } else {
                self.emit_chunk_cold(bytes, a, e, n, s);
            }
            total += s.out.len();
            rp = unsafe { rp.add(1) };
        }
        total
    }

    /// Zero-write Phase 2 segment counter for `encode_sep_macro` and
    /// `encode_fast_slice_piped` when `want_output == false`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn flush_seg_count<'a>(
        &self,
        buf_ptr: *const PipeRec,
        ends: &[u32],
        slo: usize,
        shi: usize,
        first_a: usize,
        get_doc: impl Fn() -> &'a [u8],
        s: &mut Scratch,
        view: chunk_table::View<'_, 3>,
        lview: chunk_table::LongView<'_>,
    ) -> usize {
        let mut total = 0usize;
        let base_rp = unsafe { buf_ptr.add(slo) };
        let mut rp = base_rp;
        let end_rp = unsafe { buf_ptr.add(shi) };
        while rp < end_rp {
            #[cfg(target_arch = "x86_64")]
            {
                let pf = unsafe { (*rp.add(X86_PF_DIST)).p };
                chunk_table::prefetch(pf as *const u8);
            }
            let r = unsafe { *rp };
            let empty_slot = if r.p != 0 {
                match unsafe { view.count_inline_at(r.lo, r.hi, r.p) } {
                    chunk_table::InlineHit::Hit(c) => {
                        total += c;
                        rp = unsafe { rp.add(1) };
                        continue;
                    }
                    chunk_table::InlineHit::Empty => true,
                    chunk_table::InlineHit::Spilled => false,
                }
            } else {
                false
            };
            let k = unsafe { rp.offset_from(base_rp) as usize };
            let d = get_doc();
            let a = if k == 0 { first_a } else { ends[slo + k - 1] as usize };
            let e = ends[slo + k] as usize;
            s.out.clear();
            if empty_slot {
                self.emit_chunk_fresh(&d[a..e], r.lo, r.hi, s);
            } else if r.p == 0 && r.lo != 0 {
                self.emit_long_at(d, a, e, d.len(), r.lo, r.hi, lview, s);
            } else {
                self.emit_chunk_cold(d, a, e, d.len(), s);
            }
            total += s.out.len();
            rp = unsafe { rp.add(1) };
        }
        total
    }

    /// Phase 2 span-based flush (used by >4 GiB buffers and pipelined `PretokPipe`).
    fn flush_recs_spans(
        &self,
        bytes: &[u8],
        n: usize,
        buf: &[PipeRec],
        spans: &[(usize, usize)],
        s: &mut Scratch,
        view: chunk_table::View<'_, 3>,
    ) {
        s.out.reserve(6 * buf.len() + 16);
        let mut w = s.out.len();
        let mut dst = s.out.as_mut_ptr();
        for (k, r) in buf.iter().enumerate() {
            let empty_slot = if r.p != 0 {
                match unsafe { view.emit_inline_at(r.lo, r.hi, r.p, dst.add(w)) } {
                    chunk_table::InlineHit::Hit(c) => {
                        w += c;
                        continue;
                    }
                    chunk_table::InlineHit::Empty => true,
                    chunk_table::InlineHit::Spilled => false,
                }
            } else {
                false
            };
            unsafe { s.out.set_len(w) };
            let (a, e) = spans[k];
            if empty_slot {
                self.emit_chunk_fresh(&bytes[a..e], r.lo, r.hi, s);
            } else {
                self.emit_chunk_cold(bytes, a, e, n, s);
            }
            s.out.reserve(6 * (buf.len() - k) + 16);
            w = s.out.len();
            dst = s.out.as_mut_ptr();
        }
        unsafe { s.out.set_len(w) };
    }

    /// Flush one segment `[slo..shi)` inside a pre-reserved 256-record batch.
    /// Keeps `base_out` and `wp` live across documents so short-line batches pay
    /// ONE `s.out.reserve` + ONE `s.out.set_len` per 256 chunks instead of once
    /// per document, and never even loads the document slice on warm hits.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn flush_seg_into<'a>(
        &self,
        buf_ptr: *const PipeRec,
        ends: &[u32],
        slo: usize,
        shi: usize,
        batch_cnt: usize,
        first_a: usize,
        get_doc: impl Fn() -> &'a [u8],
        s: &mut Scratch,
        base_out: &mut *mut u32,
        wp: &mut *mut u32,
        view: chunk_table::View<'_, 3>,
        lview: chunk_table::LongView<'_>,
    ) -> usize {
        let mut emitted = 0usize;
        let mut seg_start_wp = *wp;
        let base_rp = unsafe { buf_ptr.add(slo) };
        let mut rp = base_rp;
        let end_rp = unsafe { buf_ptr.add(shi) };
        while rp < end_rp {
            #[cfg(target_arch = "x86_64")]
            {
                let pf = unsafe { (*rp.add(X86_PF_DIST)).p };
                chunk_table::prefetch(pf as *const u8);
            }
            let r = unsafe { *rp };
            let empty_slot = if r.p != 0 {
                // SAFETY: caller reserved `6 * remaining_batch + 16` slots.
                match unsafe { view.emit_inline_at(r.lo, r.hi, r.p, *wp) } {
                    chunk_table::InlineHit::Hit(c) => {
                        *wp = unsafe { (*wp).add(c) };
                        rp = unsafe { rp.add(1) };
                        continue;
                    }
                    chunk_table::InlineHit::Empty => true,
                    chunk_table::InlineHit::Spilled => false,
                }
            } else {
                false
            };
            let k = unsafe { rp.offset_from(base_rp) as usize };
            let before_miss = unsafe { (*wp).offset_from(*base_out) as usize };
            emitted += unsafe { (*wp).offset_from(seg_start_wp) as usize };
            // SAFETY: [0, before_miss) initialized.
            unsafe { s.out.set_len(before_miss) };
            let d = get_doc();
            let a = if k == 0 { first_a } else { ends[slo + k - 1] as usize };
            let e = ends[slo + k] as usize;
            if empty_slot {
                self.emit_chunk_fresh(&d[a..e], r.lo, r.hi, s);
            } else if r.p == 0 && r.lo != 0 {
                self.emit_long_at(d, a, e, d.len(), r.lo, r.hi, lview, s);
            } else {
                self.emit_chunk_cold(d, a, e, d.len(), s);
            }
            let after_miss = s.out.len();
            emitted += after_miss - before_miss;
            s.out.reserve(6 * (batch_cnt - (slo + k)) + 16);
            *base_out = s.out.as_mut_ptr();
            *wp = unsafe { (*base_out).add(after_miss) };
            seg_start_wp = *wp;
            rp = unsafe { rp.add(1) };
        }
        emitted + unsafe { (*wp).offset_from(seg_start_wp) as usize }
    }

    /// Zero-`plan()` pipelined worker over a contiguous slice of `FastItem`s
    /// (every doc `< SPLIT_MIN`, `normalizer.is_ascii_identity()`, `items_pipe_ok()`).
    /// Pure-ASCII `PyASCIIObject` items (`FAST_ASCII`) bypass normalization
    /// completely even on NFC/NFD/NFKC/NFKD models (Qwen2.5/3, MiniMax, EXAONE);
    /// non-ASCII items normalize per-worker in `s.utf8` with zero upfront copy.
    #[allow(clippy::too_many_arguments)]
    fn encode_fast_slice_piped<const SPECIAL: bool, const WANT_OUTPUT: bool>(
        &self,
        items: &[FastItem],
        base_doc: usize,
        s: &mut Scratch,
        doc_counts: &mut [usize],
        bad_bytes: &mut dyn FnMut(usize),
        bad_wide: &mut dyn FnMut(usize),
    ) {
        #[cfg(target_arch = "x86_64")]
        if Self::wide_on() {
            return self.encode_fast_slice_wide::<SPECIAL, WANT_OUTPUT>(items, base_doc, s, doc_counts, bad_bytes, bad_wide);
        }
        const CAP: usize = 256;
        let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); CAP + blockscan::SCAN_SLACK + X86_PF_DIST];
        let mut ends = [0u32; CAP + blockscan::SCAN_SLACK];
        // (slo, shi, local_di, first_a, uoff, ulen) — ulen == 0 => raw/utf8 FastItem
        let mut segs: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::with_capacity(64);
        let mut cnt = 0usize;
        let mut view = self.learned.view();
        let mut lview = self.long_table.view();
        let mut ubuf = std::mem::take(&mut s.utf8);
        let need_norm = !self.normalizer.is_identity();
        let has_special = SPECIAL && self.special_ac.is_some();
        let flush = |buf: &mut [std::mem::MaybeUninit<PipeRec>],
                     total: usize,
                     ends: &[u32],
                     segs: &[(usize, usize, usize, usize, usize, usize)],
                     ubuf: &[u8],
                     s: &mut Scratch,
                     doc_counts: &mut [usize],
                     view: chunk_table::View<'_, 3>,
                     lview: chunk_table::LongView<'_>| {
            if segs.is_empty() {
                return;
            }
            Self::prime_pipe_prefetch(buf, total);
            let buf = buf.as_ptr() as *const PipeRec;
            if !WANT_OUTPUT {
                for &(slo, shi, ldi, first_a, uoff, ulen) in segs {
                    let n = self.flush_seg_count(
                        buf,
                        ends,
                        slo,
                        shi,
                        first_a,
                        || {
                            if ulen != 0 {
                                &ubuf[uoff..uoff + ulen]
                            } else {
                                let it = items[ldi];
                                unsafe { std::slice::from_raw_parts(it.ptr, it.len()) }
                            }
                        },
                        s,
                        view,
                        lview,
                    );
                    doc_counts[ldi] += n;
                }
                return;
            }
            s.out.reserve(6 * total + 16);
            let mut base_out = s.out.as_mut_ptr();
            let mut wp = unsafe { base_out.add(s.out.len()) };
            for &(slo, shi, ldi, first_a, uoff, ulen) in segs {
                let n = self.flush_seg_into(
                    buf,
                    ends,
                    slo,
                    shi,
                    total,
                    first_a,
                    || {
                        if ulen != 0 {
                            &ubuf[uoff..uoff + ulen]
                        } else {
                            let it = items[ldi];
                            unsafe { std::slice::from_raw_parts(it.ptr, it.len()) }
                        }
                    },
                    s,
                    &mut base_out,
                    &mut wp,
                    view,
                    lview,
                );
                doc_counts[ldi] += n;
            }
            unsafe { s.out.set_len(wp.offset_from(base_out) as usize) };
        };

        for (ldi, &it) in items.iter().enumerate() {
            let tag = it.tag();
            let raw_len = it.len();
            if raw_len == 0 {
                continue;
            }
            if tag >= FAST_WIDE1 {
                if cnt == 0 {
                    ubuf.clear();
                } else if raw_len > 16384 {
                    flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, doc_counts, view, lview);
                    cnt = 0;
                    segs.clear();
                    ubuf.clear();
                }
                let uoff = ubuf.len();
                if it.append_wide_utf8(&mut ubuf).is_err() {
                    ubuf.truncate(uoff);
                    bad_wide(base_doc + ldi);
                    continue;
                }
                if has_special && self.special_prefilter.find_first(&ubuf[uoff..]).is_some() {
                    if cnt > 0 {
                        flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, doc_counts, view, lview);
                        cnt = 0;
                        segs.clear();
                    }
                    let txt = unsafe { std::str::from_utf8_unchecked(&ubuf[uoff..]) };
                    let before = s.out.len();
                    self.encode_special_into(txt, s);
                    doc_counts[ldi] += s.out.len() - before;
                    if !WANT_OUTPUT {
                        s.out.clear();
                    }
                    ubuf.truncate(uoff);
                    continue;
                }
                if need_norm {
                    // SAFETY: `append_wide_utf8` succeeded so `ubuf[uoff..]` is valid UTF-8.
                    let norm_owned = {
                        let txt = unsafe { std::str::from_utf8_unchecked(&ubuf[uoff..]) };
                        match self.normalizer.apply(txt) {
                            std::borrow::Cow::Borrowed(_) => None,
                            std::borrow::Cow::Owned(ns) => Some(ns),
                        }
                    };
                    if let Some(ns) = norm_owned {
                        ubuf.truncate(uoff);
                        ubuf.extend_from_slice(ns.as_bytes());
                    }
                }
                let ulen = ubuf.len() - uoff;
                if ulen == 0 {
                    continue;
                }
                let mut scan = blockscan::Scan::new(0);
                let mut a = 0usize;
                loop {
                    if cnt == 0 {
                        view = self.learned.view();
                        lview = self.long_table.view();
                    }
                    let d = &ubuf[uoff..uoff + ulen];
                    let k1 = scan.fill(self.kind, d, ulen, &mut ends, cnt, CAP);
                    if k1 == cnt {
                        break;
                    }
                    let first_a = a;
                    a = Self::fill_recs(d, &ends, cnt, k1, a, buf.as_mut_ptr(), view, lview);
                    segs.push((cnt, k1, ldi, first_a, uoff, ulen));
                    cnt = k1;
                    if cnt >= CAP {
                        flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, doc_counts, view, lview);
                        cnt = 0;
                        segs.clear();
                    }
                    if a >= ulen {
                        break;
                    }
                }
                continue;
            }
            let d = unsafe { std::slice::from_raw_parts(it.ptr, raw_len) };
            if has_special && tag != FAST_RAW && self.special_prefilter.find_first(d).is_some() {
                if cnt > 0 {
                    flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, doc_counts, view, lview);
                    cnt = 0;
                    segs.clear();
                }
                let txt = unsafe { std::str::from_utf8_unchecked(d) };
                let before = s.out.len();
                self.encode_special_into(txt, s);
                doc_counts[ldi] += s.out.len() - before;
                if !WANT_OUTPUT {
                    s.out.clear();
                }
                continue;
            }
            let mut check_utf8 = tag == FAST_RAW;
            if need_norm && tag != FAST_ASCII {
                let txt = if tag == FAST_RAW {
                    check_utf8 = false;
                    match simdutf8::basic::from_utf8(d) {
                        Ok(t) => t,
                        Err(_) => {
                            bad_bytes(base_doc + ldi);
                            continue;
                        }
                    }
                } else {
                    // SAFETY: `FAST_UTF8` comes from CPython's cached UTF-8 buffer.
                    unsafe { std::str::from_utf8_unchecked(d) }
                };
                if let std::borrow::Cow::Owned(ns) = self.normalizer.apply(txt) {
                    if cnt == 0 {
                        ubuf.clear();
                    } else if ns.len() > 16384 {
                        flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, doc_counts, view, lview);
                        cnt = 0;
                        segs.clear();
                        ubuf.clear();
                    }
                    let uoff = ubuf.len();
                    ubuf.extend_from_slice(ns.as_bytes());
                    let ulen = ubuf.len() - uoff;
                    if ulen == 0 {
                        continue;
                    }
                    let mut scan = blockscan::Scan::new(0);
                    let mut a = 0usize;
                    loop {
                        if cnt == 0 {
                            view = self.learned.view();
                            lview = self.long_table.view();
                        }
                        let nd = &ubuf[uoff..uoff + ulen];
                        let k1 = scan.fill(self.kind, nd, ulen, &mut ends, cnt, CAP);
                        if k1 == cnt {
                            break;
                        }
                        let first_a = a;
                        a = Self::fill_recs(nd, &ends, cnt, k1, a, buf.as_mut_ptr(), view, lview);
                        segs.push((cnt, k1, ldi, first_a, uoff, ulen));
                        cnt = k1;
                        if cnt >= CAP {
                            flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, doc_counts, view, lview);
                            cnt = 0;
                            segs.clear();
                        }
                        if a >= ulen {
                            break;
                        }
                    }
                    continue;
                }
            }
            let mut scan = blockscan::Scan::new_checked(0, check_utf8);
            let mut a = 0usize;
            loop {
                if cnt == 0 {
                    view = self.learned.view();
                    lview = self.long_table.view();
                }
                let k1 = scan.fill(self.kind, d, raw_len, &mut ends, cnt, CAP);
                if k1 == cnt {
                    break;
                }
                let first_a = a;
                a = Self::fill_recs(d, &ends, cnt, k1, a, buf.as_mut_ptr(), view, lview);
                segs.push((cnt, k1, ldi, first_a, 0, 0));
                cnt = k1;
                if cnt >= CAP {
                    flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, doc_counts, view, lview);
                    cnt = 0;
                    segs.clear();
                }
                if a >= raw_len {
                    break;
                }
            }
            if !scan.finish_utf8(d, raw_len) {
                bad_bytes(base_doc + ldi);
            }
        }
        flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, doc_counts, view, lview);
        ubuf.clear();
        s.utf8 = ubuf;
    }

    /// Run `ntask` tasks on `nt` threads and join their tokens in order (see
    /// `ordered.rs`). `encode_task(k, s, &mut local)` appends those of task `k`
    /// to the empty `s.out`; `cap` is a likely bound for all of them. Without
    /// `want_output` the tokens are dropped.
    #[allow(clippy::too_many_arguments)]
    fn run_decoupled_tasks<O: OutTok, W>(
        &self,
        ntask: usize,
        cap: usize,
        num_threads: usize,
        nt: usize,
        want_output: bool,
        init_worker: impl Fn() -> W + Sync,
        encode_task: impl Fn(usize, &mut Scratch, &mut W) + Sync,
    ) -> Vec<O> {
        let ord = ordered::Ordered::<O>::new(ntask, if want_output { cap } else { 0 }, nt);
        let worker = || {
            self.with_scratch(|s| {
                let saved = std::mem::take(&mut s.out);
                let mut local = init_worker();
                if want_output {
                    let mut spare = std::mem::take(&mut s.task_out);
                    ord.work(&mut spare, |k, v| {
                        std::mem::swap(&mut s.out, v);
                        encode_task(k, s, &mut local);
                        std::mem::swap(&mut s.out, v);
                    });
                    s.keep_task_out(spare);
                } else {
                    while let Some(k) = ord.take() {
                        s.out.clear();
                        encode_task(k, s, &mut local);
                    }
                }
                s.out = saved;
            })
        };
        Self::on_threads(num_threads, nt, ntask, worker);
        if want_output { ord.finish() } else { Vec::new() }
    }

    /// Run `f`, which shares out `ntask` tasks, on up to `nt` threads
    /// (`num_threads` as the caller of a batch method gave it).
    fn on_threads(num_threads: usize, nt: usize, ntask: usize, f: impl Fn() + Sync) {
        let pool = if num_threads == 0 || nt <= 1 { None } else { fixed_pool(nt) };
        team::run(nt.min(ntask).saturating_sub(1), pool.as_deref(), &f);
    }

    /// Run `task(0..ntask)`, each on one of `nt` threads and with an empty
    /// `s.out`, whose contents are dropped afterwards.
    fn run_tasks(&self, ntask: usize, num_threads: usize, nt: usize, task: impl Fn(usize, &mut Scratch) + Sync) {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let next = AtomicUsize::new(0);
        let worker = || {
            self.with_scratch(|s| {
                let buf = s.task_out.pop().unwrap_or_default();
                let saved = std::mem::replace(&mut s.out, buf);
                loop {
                    let k = next.fetch_add(1, Relaxed);
                    if k >= ntask {
                        break;
                    }
                    s.out.clear();
                    task(k, s);
                }
                let buf = std::mem::replace(&mut s.out, saved);
                s.keep_task_out(vec![buf]);
            })
        };
        Self::on_threads(num_threads, nt, ntask, worker);
    }

    /// More tokens than are likely in texts of `len` units with this
    /// [`FastItem::work`]: 2 for 3 letters of ASCII, 4 for 3 Chinese characters.
    fn likely_tokens(len: usize, work: usize) -> usize {
        len / 3 * 2 + work.saturating_sub(len) / 9 * 2
    }

    /// The least [`FastItem::work`] that is worth waking other threads for.
    const PAR_MIN_WORK: usize = 48 << 10;

    /// The work of one task out of `work` for `nt` threads, at most `max`: small
    /// enough for all threads to finish at about the same time.
    fn task_unit(work: usize, nt: usize, max: usize) -> usize {
        (work / (nt * 32)).clamp(1 << 14, max).min((work / (nt * 4)).max(1 << 12))
    }

    /// Ranges of `items` with about `unit` of the `work` each, if `lim` units
    /// of an item are read.
    fn cut_tasks(items: &[FastItem], work: usize, unit: usize, lim: usize) -> Vec<(usize, usize)> {
        let mut v = Vec::with_capacity(work / unit + 4);
        let (mut st, mut acc) = (0usize, 0usize);
        for (i, it) in items.iter().enumerate() {
            acc += it.work(lim);
            if acc >= unit {
                v.push((st, i + 1));
                st = i + 1;
                acc = 0;
            }
        }
        if st < items.len() {
            v.push((st, items.len()));
        }
        v
    }

    /// Start with the longest documents, so that none is left for the end.
    fn long_first(items: &[FastItem], tasks: &mut [(usize, usize)]) {
        if items.iter().any(|it| it.len() >= SPLIT_MIN) {
            tasks.sort_by_cached_key(|&(lo, hi)| std::cmp::Reverse(items[lo..hi].iter().map(|it| it.len()).max()));
        }
    }

    /// May every document of `batch` be encoded in one piece? With several
    /// threads, one that is longer than `1/part` of a thread's share of the
    /// text would keep the others waiting (`part` is 1 for tasks that are
    /// sorted by `long_first`).
    fn whole_docs(&self, batch: &FastBatch, num_threads: usize, part: usize) -> bool {
        let max = batch.max_len;
        max < SPLIT_MIN
            || (max < 1 << 26
                && self.normalizer.is_ascii_identity()
                && self.items_pipe_ok()
                && (num_threads == 1 || max <= batch.total_len / (part * Self::threads_for(num_threads))))
    }

    /// Threads to use for `num_threads` of a batch method.
    fn threads_for(num_threads: usize) -> usize {
        if num_threads == 0 { rayon::current_num_threads() } else { num_threads.min(1024) }.max(1)
    }

    /// `list[list[int]]` for the documents of [`Self::encode_fast_short_t`]
    /// in one pass: each task writes its tokens into the storage of the lists
    /// while they are in its cache. The second list holds the masks of
    /// `frame`. `None` where this is not possible.
    #[cfg(not(any(PyPy, GraalPy)))]
    #[allow(clippy::type_complexity)]
    fn encode_fast_short_lists<'py, const SPECIAL: bool>(
        &self,
        py: Python<'py>,
        batch: &FastBatch<'py>,
        num_threads: usize,
        frame: RowFrame,
    ) -> Option<Result<(Bound<'py, PyList>, Option<Bound<'py, PyList>>), BadInput>> {
        use pyo3::ffi;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let items = &batch.items[..];
        let cap = frame.budget.map(|b| (b, frame.trunc_left)).filter(|_| frame.early);
        let lim = cap.map_or(usize::MAX, Self::read_limit);
        let (total_len, work) = match cap {
            Some(_) => items.iter().fold((0, 0), |(n, w), it| (n + it.len().min(lim), w + it.work(lim))),
            None => (batch.total_len, batch.work),
        };
        let large = work >= Self::PAR_MIN_WORK;
        if !large && total_len < 512 * items.len() {
            // CPython has a faster allocator for a few short lists
            return None;
        }
        let raw = raw_obj::current(py)?;
        let pool = self.ints(py).pool?;
        let nt = if large && num_threads != 1 && parallel_ok() { Self::threads_for(num_threads) } else { 1 };
        // the tokens of a task and what is made of them fit in the cache
        let mut tasks = Self::cut_tasks(items, work, if nt == 1 { 1 << 17 } else { Self::task_unit(work, nt, 1 << 18) }, lim);
        if nt > 1 && cap.is_none() {
            Self::long_first(items, &mut tasks);
        }
        /// storage of a list and of its mask (null: not made yet), and their
        /// length; for a short list, where its ids are (first an offset in
        /// `short` of its task)
        #[derive(Clone, Copy)]
        struct Row {
            ids: *mut *mut ffi::PyObject,
            mask: *mut *mut ffi::PyObject,
            n: usize,
        }
        // CPython has a fast allocator of its own up to 512 bytes, for which
        // the GIL is needed
        const SHORT: usize = 512 / std::mem::size_of::<usize>();
        // a mask is quickly filled: only long ones are worth the way to
        // another thread and back
        const SHORT_MASK: usize = 4096;
        let mut rows = vec![Row { ids: std::ptr::null_mut(), mask: std::ptr::null_mut(), n: 0 }; items.len()];
        // SAFETY: plain addresses; a task writes the rows of its own documents
        unsafe impl Send for Row {}
        let RowFrame { prefix, suffix, budget, trunc_left, mask, .. } = frame;
        let to = Slots(rows.as_mut_ptr());
        // rows with ids outside the pool, which need the GIL
        let outside: std::sync::Mutex<Vec<(usize, Vec<u32>)>> = std::sync::Mutex::new(Vec::new());
        // the ids of the short lists of each task
        let shorts: std::sync::Mutex<Vec<Vec<u32>>> = std::sync::Mutex::new(Vec::new());
        let (bad_doc, bad_wide) = (AtomicUsize::new(usize::MAX), AtomicUsize::new(usize::MAX));
        self.maybe_detach(py, work, || {
            self.run_tasks(tasks.len(), num_threads, nt, |k, s| {
                let (lo, hi) = tasks[k];
                let mut counts = std::mem::take(&mut s.task_counts);
                counts.clear();
                counts.resize(hi - lo, 0);
                if cap.is_some() {
                    let mut wide_buf = Vec::new();
                    for (i, c) in counts.iter_mut().enumerate() {
                        let before = s.out.len();
                        match self.encode_item_cap(items[lo + i], lo + i, SPECIAL, cap, &mut wide_buf, s) {
                            Ok(()) => {}
                            Err(BadInput::Wide(d)) => _ = bad_wide.fetch_min(d, Relaxed),
                            Err(BadInput::Bytes(d)) => _ = bad_doc.fetch_min(d, Relaxed),
                        }
                        *c = s.out.len() - before;
                    }
                } else {
                    self.encode_fast_slice_piped::<SPECIAL, true>(
                        &items[lo..hi],
                        lo,
                        s,
                        &mut counts,
                        &mut |d| { bad_doc.fetch_min(d, Relaxed); },
                        &mut |d| { bad_wide.fetch_min(d, Relaxed); },
                    );
                }
                let mut rest = &s.out[..];
                let around = prefix.len() + suffix.len();
                let len = |c: usize| around + budget.map_or(c, |b| c.min(b));
                let mut short = Vec::with_capacity(counts.iter().map(|&c| len(c)).filter(|&n| n <= SHORT).sum());
                for (i, &c) in counts.iter().enumerate() {
                    let ids;
                    (ids, rest) = rest.split_at(c);
                    let n = len(c);
                    let keep = n - around;
                    let ids = if trunc_left { &ids[c - keep..] } else { &ids[..keep] };
                    if n <= SHORT {
                        let at = short.len();
                        for part in [prefix, ids, suffix] {
                            short.extend_from_slice(part);
                        }
                        // SAFETY: row `lo + i` is ours
                        unsafe { to.at(lo + i).write(Row { ids: at as *mut _, mask: std::ptr::null_mut(), n }) };
                        continue;
                    }
                    // SAFETY: new storage for `n` items; row `lo + i` is ours
                    unsafe {
                        let p = raw.items(n);
                        let mut at = p;
                        let mut all = true;
                        for part in [prefix, ids, suffix] {
                            if !part.is_empty() {
                                all &= pool.fill(part, at);
                                at = at.add(part.len());
                            }
                        }
                        if !all {
                            outside.lock().unwrap_or_else(|e| e.into_inner()).push((lo + i, [prefix, ids, suffix].concat()));
                        }
                        let ones = if mask && n > SHORT_MASK { raw.items(n) } else { std::ptr::null_mut() };
                        if !ones.is_null() {
                            pool.fill_same(1, ones, n);
                        }
                        to.at(lo + i).write(Row { ids: p, mask: ones, n });
                    }
                }
                if !short.is_empty() {
                    for i in lo..hi {
                        // SAFETY: as above; the ids stay where they are
                        unsafe {
                            let row = &mut *to.at(i);
                            if row.n <= SHORT {
                                row.ids = short.as_ptr().add(row.ids as usize) as *mut _;
                            }
                        }
                    }
                    shorts.lock().unwrap_or_else(|e| e.into_inner()).push(short);
                }
                s.task_counts = counts;
            })
        });
        let bad = match (bad_wide.into_inner(), bad_doc.into_inner()) {
            (usize::MAX, usize::MAX) => None,
            (usize::MAX, d) => Some(BadInput::Bytes(d)),
            (d, _) => Some(BadInput::Wide(d)),
        };
        if let Some(bad) = bad {
            for row in rows.iter().filter(|r| r.n > SHORT) {
                // SAFETY: nobody else has them
                unsafe {
                    raw_obj::free_items(row.ids);
                    raw_obj::free_items(row.mask);
                }
            }
            return Some(Err(bad));
        }
        // SAFETY: every slot holds an owned (immortal) int once the rows in
        // `outside` are complete; the GIL is held
        unsafe {
            for (row, ids) in outside.into_inner().unwrap_or_else(|e| e.into_inner()) {
                Self::fill_outside(pool, &ids, rows[row].ids);
            }
            let new_list = |n: usize| {
                let l = ffi::PyList_New(n as ffi::Py_ssize_t);
                assert!(!l.is_null(), "list alloc");
                (l, (*(l as *mut ffi::PyListObject)).ob_item)
            };
            let outer = new_list(rows.len()).0;
            let masks = mask.then(|| new_list(rows.len()).0);
            for (i, row) in rows.iter().enumerate() {
                let ones = || {
                    let (l, items) = new_list(row.n);
                    pool.fill_same(1, items, row.n);
                    l
                };
                let m = mask.then(|| if row.mask.is_null() { ones() } else { raw.list(row.mask, row.n) });
                let l = if row.n > SHORT {
                    raw.list(row.ids, row.n)
                } else {
                    let (l, items) = new_list(row.n);
                    let ids: &[u32] = if row.n == 0 { &[] } else { std::slice::from_raw_parts(row.ids as *const u32, row.n) };
                    if !pool.fill(ids, items) {
                        Self::fill_outside(pool, ids, items);
                    }
                    l
                };
                untrack_int_list(l);
                ffi::PyList_SET_ITEM(outer, i as ffi::Py_ssize_t, l);
                if let (Some(m), Some(masks)) = (m, masks) {
                    untrack_int_list(m);
                    ffi::PyList_SET_ITEM(masks, i as ffi::Py_ssize_t, m);
                }
            }
            let own = |l| Bound::from_owned_ptr(py, l).cast_into_unchecked();
            Some(Ok((own(outer), masks.map(own))))
        }
    }

    /// Zero-`plan()` batch engine for `list[str]` / `list[bytes]` where every
    /// document is `< SPLIT_MIN` (`256 KiB`), `normalizer.is_ascii_identity()`,
    /// `items_pipe_ok()`, and `sep.is_none()`. Eliminates `Vec<Src>`, `norm`,
    /// `items`, `trusted`, and `item_counts` (~24 MB on 400K-line corpora).
    fn encode_fast_short_t<O: OutTok, const SPECIAL: bool>(
        &self,
        items: &[FastItem],
        total_len: usize,
        work: usize,
        num_threads: usize,
        want_output: bool,
    ) -> Result<(Vec<O>, Vec<usize>), BadInput> {
        use std::sync::atomic::{AtomicUsize, Ordering::*};
        let n = items.len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut doc_counts = vec![0usize; n];
        let bad_doc = AtomicUsize::new(usize::MAX);
        let bad_wide = AtomicUsize::new(usize::MAX);
        let nt = Self::threads_for(num_threads);
        let tasks = if nt > 1 && work >= Self::PAR_MIN_WORK && parallel_ok() {
            let mut v = Self::cut_tasks(items, work, Self::task_unit(work, nt, 1 << 20), usize::MAX);
            if !want_output {
                Self::long_first(items, &mut v);
            }
            v
        } else {
            Vec::new()
        };

        let out = if tasks.len() <= 1 {
            let raw = self.with_scratch(|s| {
                let saved = std::mem::take(&mut s.out);
                if want_output {
                    let (out, used) = spare::vec(Self::likely_tokens(total_len, work) / 4 * 3 + 16);
                    s.out = out;
                    if used == 0 {
                        chunk_table::advise_hugepage(s.out.as_mut_ptr() as *mut u8, s.out.capacity() * 4);
                    }
                }
                if want_output {
                    self.encode_fast_slice_piped::<SPECIAL, true>(
                        items,
                        0,
                        s,
                        &mut doc_counts,
                        &mut |d| { bad_doc.fetch_min(d, Relaxed); },
                        &mut |d| { bad_wide.fetch_min(d, Relaxed); },
                    );
                } else {
                    self.encode_fast_slice_piped::<SPECIAL, false>(
                        items,
                        0,
                        s,
                        &mut doc_counts,
                        &mut |d| { bad_doc.fetch_min(d, Relaxed); },
                        &mut |d| { bad_wide.fetch_min(d, Relaxed); },
                    );
                }
                std::mem::replace(&mut s.out, saved)
            });
            if want_output { O::from_u32(raw) } else { Vec::new() }
        } else {
            struct DcPtr(*mut usize);
            unsafe impl Sync for DcPtr {}
            impl DcPtr {
                fn get(&self) -> *mut usize { self.0 }
            }
            let dc_ptr = DcPtr(doc_counts.as_mut_ptr());
            self.run_decoupled_tasks::<O, ()>(
                tasks.len(),
                Self::likely_tokens(total_len, work) + 4096,
                num_threads,
                nt,
                want_output,
                || (),
                |k, s, _| {
                    let (lo, hi) = tasks[k];
                    // SAFETY: tasks partition `0..n` into disjoint `[lo..hi)` slices.
                    let dc_slice = unsafe { std::slice::from_raw_parts_mut(dc_ptr.get().add(lo), hi - lo) };
                    if want_output {
                        self.encode_fast_slice_piped::<SPECIAL, true>(
                            &items[lo..hi],
                            lo,
                            s,
                            dc_slice,
                            &mut |d| { bad_doc.fetch_min(d, Relaxed); },
                            &mut |d| { bad_wide.fetch_min(d, Relaxed); },
                        );
                    } else {
                        self.encode_fast_slice_piped::<SPECIAL, false>(
                            &items[lo..hi],
                            lo,
                            s,
                            dc_slice,
                            &mut |d| { bad_doc.fetch_min(d, Relaxed); },
                            &mut |d| { bad_wide.fetch_min(d, Relaxed); },
                        );
                    }
                },
            )
        };
        let bw = bad_wide.load(Relaxed);
        if bw != usize::MAX {
            return Err(BadInput::Wide(bw));
        }
        let bad = bad_doc.load(Relaxed);
        if bad != usize::MAX {
            return Err(BadInput::Bytes(bad));
        }
        Ok((out, doc_counts))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_items_piped<const WANT_OUTPUT: bool>(
        &self,
        texts: &[Src<'_>],
        norm: &[std::borrow::Cow<'_, [u8]>],
        trusted: &[bool],
        items: &[(u32, usize, usize, bool)],
        s: &mut Scratch,
        counts: &mut [u32],
        bad_bytes: &mut dyn FnMut(u32),
        bad_wide: &mut dyn FnMut(u32),
    ) {
        #[cfg(target_arch = "x86_64")]
        if Self::wide_on() {
            return self.encode_items_wide::<WANT_OUTPUT>(texts, norm, trusted, items, s, counts, bad_bytes, bad_wide);
        }
        const CAP: usize = 256;
        let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); CAP + blockscan::SCAN_SLACK + X86_PF_DIST];
        let mut ends = [0u32; CAP + blockscan::SCAN_SLACK];
        // (seg_lo, seg_hi, item_idx, first_a, ubuf_off, ubuf_len) — ubuf_len == 0 => norm[doc]
        let mut segs: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::with_capacity(64);
        let mut cnt = 0usize;
        let mut view = self.learned.view();
        let mut lview = self.long_table.view();
        let mut ubuf = std::mem::take(&mut s.utf8);
        let flush = |buf: &mut [std::mem::MaybeUninit<PipeRec>],
                     total: usize,
                     ends: &[u32],
                     segs: &[(usize, usize, usize, usize, usize, usize)],
                     ubuf: &[u8],
                     s: &mut Scratch,
                     counts: &mut [u32],
                     view: chunk_table::View<'_, 3>,
                     lview: chunk_table::LongView<'_>| {
            if segs.is_empty() {
                return;
            }
            Self::prime_pipe_prefetch(buf, total);
            let buf = buf.as_ptr() as *const PipeRec;
            if !WANT_OUTPUT {
                for &(slo, shi, ii, first_a, uoff, ulen) in segs {
                    let n = self.flush_seg_count(
                        buf,
                        ends,
                        slo,
                        shi,
                        first_a,
                        || {
                            if ulen != 0 {
                                &ubuf[uoff..uoff + ulen]
                            } else {
                                &norm[items[ii].0 as usize]
                            }
                        },
                        s,
                        view,
                        lview,
                    );
                    counts[ii] += n as u32;
                }
                return;
            }
            s.out.reserve(6 * total + 16);
            let mut base_out = s.out.as_mut_ptr();
            let mut wp = unsafe { base_out.add(s.out.len()) };
            for &(slo, shi, ii, first_a, uoff, ulen) in segs {
                let n = self.flush_seg_into(
                    buf,
                    ends,
                    slo,
                    shi,
                    total,
                    first_a,
                    || {
                        if ulen != 0 {
                            &ubuf[uoff..uoff + ulen]
                        } else {
                            &norm[items[ii].0 as usize]
                        }
                    },
                    s,
                    &mut base_out,
                    &mut wp,
                    view,
                    lview,
                );
                counts[ii] += n as u32;
            }
            unsafe { s.out.set_len(wp.offset_from(base_out) as usize) };
        };
        let defer_norm = self.parallel_unicode_norm();
        for (ii, &(doc, a0, b0, seg)) in items.iter().enumerate() {
            if let Src::Wide(w) = texts[doc as usize] {
                if cnt == 0 {
                    ubuf.clear();
                } else if b0 - a0 > 16384 {
                    flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, counts, view, lview);
                    cnt = 0;
                    segs.clear();
                    ubuf.clear();
                }
                let uoff = ubuf.len();
                if w.append_utf8(a0, b0, &mut ubuf).is_err() {
                    ubuf.truncate(uoff);
                    bad_wide(doc);
                    continue;
                }
                let ustop = ubuf.len() - uoff;
                if ustop == 0 {
                    continue;
                }
                // Newline cuts need a letter for GPT-2 whitespace look-ahead.
                // At a block_cut, terminate the alphanumeric with a space.
                if seg && b0 < w.len {
                    ubuf.push(if ubuf.last() == Some(&b'\n') { b'a' } else { b' ' });
                }
                let ulen = ubuf.len() - uoff;
                if ulen > u32::MAX as usize {
                    flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, counts, view, lview);
                    cnt = 0;
                    segs.clear();
                    let before = s.out.len();
                    self.encode_range(&ubuf[uoff..uoff + ulen], 0, ustop, s);
                    counts[ii] += (s.out.len() - before) as u32;
                    ubuf.clear();
                    continue;
                }
                let mut scan = blockscan::Scan::new(0);
                let mut a = 0usize;
                loop {
                    if cnt == 0 {
                        view = self.learned.view();
                        lview = self.long_table.view();
                    }
                    let d = &ubuf[uoff..uoff + ulen];
                    let k1 = scan.fill(self.kind, d, ustop, &mut ends, cnt, CAP);
                    if k1 == cnt {
                        break;
                    }
                    let first_a = a;
                    a = Self::fill_recs(d, &ends, cnt, k1, a, buf.as_mut_ptr(), view, lview);
                    segs.push((cnt, k1, ii, first_a, uoff, ulen));
                    cnt = k1;
                    if cnt >= CAP {
                        flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, counts, view, lview);
                        cnt = 0;
                        segs.clear();
                    }
                    if a >= ustop {
                        break;
                    }
                }
                continue;
            }
            let d: &[u8] = &norm[doc as usize];
            let n = d.len();
            let (start, stop) = if seg { (a0, b0) } else { (0, n) };
            let mut need_utf8_check = !trusted[doc as usize];
            if defer_norm {
                if need_utf8_check && simdutf8::basic::from_utf8(&d[start..stop]).is_err() {
                    bad_bytes(doc);
                    continue;
                }
                need_utf8_check = false;
                // SAFETY: `trusted` or validated immediately above; `split_points`
                // cuts strictly on ASCII char boundaries.
                let sub = unsafe { std::str::from_utf8_unchecked(&d[start..stop]) };
                if let std::borrow::Cow::Owned(norm_s) = self.normalizer.apply(sub) {
                    if cnt == 0 {
                        ubuf.clear();
                    } else if norm_s.len() > 16384 {
                        flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, counts, view, lview);
                        cnt = 0;
                        segs.clear();
                        ubuf.clear();
                    }
                    let uoff = ubuf.len();
                    ubuf.extend_from_slice(norm_s.as_bytes());
                    let ustop = ubuf.len() - uoff;
                    if ustop == 0 {
                        continue;
                    }
                    if seg && stop < n {
                        // Each cut is before an ASCII byte.
                        ubuf.push(d[stop]);
                    }
                    let ulen = ubuf.len() - uoff;
                    if ulen > u32::MAX as usize {
                        flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, counts, view, lview);
                        cnt = 0;
                        segs.clear();
                        let before = s.out.len();
                        self.encode_range(&ubuf[uoff..uoff + ulen], 0, ustop, s);
                        counts[ii] += (s.out.len() - before) as u32;
                        ubuf.clear();
                        continue;
                    }
                    let mut scan = blockscan::Scan::new(0);
                    let mut a = 0usize;
                    loop {
                        if cnt == 0 {
                            view = self.learned.view();
                            lview = self.long_table.view();
                        }
                        let ud = &ubuf[uoff..uoff + ulen];
                        let k1 = scan.fill(self.kind, ud, ustop, &mut ends, cnt, CAP);
                        if k1 == cnt {
                            break;
                        }
                        let first_a = a;
                        a = Self::fill_recs(ud, &ends, cnt, k1, a, buf.as_mut_ptr(), view, lview);
                        segs.push((cnt, k1, ii, first_a, uoff, ulen));
                        cnt = k1;
                        if cnt >= CAP {
                            flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, counts, view, lview);
                            cnt = 0;
                            segs.clear();
                        }
                        if a >= ustop {
                            break;
                        }
                    }
                    continue;
                }
            }
            if n > u32::MAX as usize {
                if need_utf8_check && simdutf8::basic::from_utf8(&d[start..stop]).is_err() {
                    bad_bytes(doc);
                    continue;
                }
                flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, counts, view, lview);
                cnt = 0;
                segs.clear();
                let before = s.out.len();
                self.encode_range(d, start, stop, s);
                counts[ii] += (s.out.len() - before) as u32;
                continue;
            }
            let mut scan = blockscan::Scan::new_checked(start, need_utf8_check);
            let mut a = start;
            loop {
                if cnt == 0 {
                    view = self.learned.view();
                    lview = self.long_table.view();
                }
                let k1 = scan.fill(self.kind, d, stop, &mut ends, cnt, CAP);
                if k1 == cnt {
                    break;
                }
                let first_a = a;
                a = Self::fill_recs(d, &ends, cnt, k1, a, buf.as_mut_ptr(), view, lview);
                segs.push((cnt, k1, ii, first_a, 0, 0));
                cnt = k1;
                if cnt >= CAP {
                    flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, counts, view, lview);
                    cnt = 0;
                    segs.clear();
                }
                if a >= stop {
                    break;
                }
            }
            if !scan.finish_utf8(d, stop) {
                bad_bytes(doc);
            }
        }
        flush(&mut buf, cnt, &ends[..cnt], &segs, &ubuf, s, counts, view, lview);
        ubuf.clear();
        s.utf8 = ubuf;
    }

    /// Out-of-line `emit_chunk` for the hot loop's miss path, so the hot loop
    /// doesn't carry the merge/cache code (and its register pressure) inline.
    #[cold]
    #[inline(never)]
    fn emit_chunk_cold(&self, bytes: &[u8], pos: usize, end: usize, n: usize, s: &mut Scratch) {
        self.emit_chunk_impl::<true>(bytes, pos, end, n, s);
    }

    /// Encode one pre-token chunk [pos, end) (Merge::Auto): load-time table,
    /// then the per-thread cache, then the exact merge (memoized).
    #[inline(always)]
    fn emit_chunk(&self, bytes: &[u8], pos: usize, end: usize, n: usize, s: &mut Scratch) {
        self.emit_chunk_impl::<true>(bytes, pos, end, n, s);
    }

    /// Fast path for a prefetched 16..=31 byte chunk (`r.p == 0 && r.lo != 0`):
    /// probes the already-in-L1 `LSlot` directly before falling back on cold miss.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_long_at(
        &self,
        bytes: &[u8],
        pos: usize,
        end: usize,
        n: usize,
        addr: u64,
        h: u64,
        lview: chunk_table::LongView<'_>,
        s: &mut Scratch,
    ) {
        let len = end - pos;
        let k = chunk_table::pack32_at(&bytes[..n], pos, len);
        match unsafe { lview.get_into_at(k, addr, &mut s.out) } {
            chunk_table::LongHit::Hit => return,
            chunk_table::LongHit::Empty => {
                // Only re-check current table if `long_table` grew during this 256-chunk batch
                // (avoids a redundant L3/DRAM probe on 99.99% of cold 16..=31B chunks).
                if !lview.is_current(&self.long_table) {
                    if let chunk_table::LongHit::Hit = self.long_table.get_into(k, h, &mut s.out) {
                        return;
                    }
                }
                let key = &bytes[pos..end];
                let st = s.out.len();
                #[cfg(test)]
                perf::LONG_MERGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if self.process_long(bytes, pos, end, n, s) && !self.door.seen(h) {
                    return;
                }
                let (out, lc) = (&s.out, &mut s.long_cache);
                let res = &out[st..];
                if !self.long_table.put(k, h, res) {
                    let bh = chunk_table::hash_bytes(key);
                    lc.put_h(self.uid, key, bh, res);
                    let _ = self.spill.put_h(key, bh, res);
                }
                return;
            }
            chunk_table::LongHit::Spilled => {}
        }
        self.emit_chunk_cold(bytes, pos, end, n, s);
    }

    /// Cold-miss fast path when `emit_inline_at` just saw an empty slot (`m == 0`):
    /// checks the read-only load-time `chunk_table` first (demand-paging any
    /// unseeded vocab token in ~20 ns with zero BPE merges), else merges once.
    #[cold]
    #[inline(never)]
    fn emit_chunk_fresh(&self, chunk: &[u8], lo: u64, hi: u64, s: &mut Scratch) {
        let h = chunk_table::hash(lo, hi);
        if let Some(t) = self.chunk_table.get_h(lo, hi, h) {
            s.out.push(t);
            self.learned.put(lo, hi, h, &[t]);
            return;
        }
        if !s.dyn_cache.owned_by(self.uid) {
            self.process_chunk_impl::<true>(chunk, s, Merge::Auto);
            return;
        }
        let st = s.out.len();
        #[cfg(test)]
        perf::MERGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.process_chunk_impl::<true>(chunk, s, Merge::Auto);
        let (out, dc) = (&s.out, &mut s.dyn_cache);
        let res = &out[st..];
        if !self.learned.put_6(lo, hi, h, res) {
            dc.put(lo, hi, res);
            let _ = self.spill.put(chunk, res);
        }
    }

    #[inline(always)]
    fn emit_chunk_impl<const VOCAB: bool>(&self, bytes: &[u8], pos: usize, end: usize, n: usize, s: &mut Scratch) {
        let len = end - pos;
        if len.wrapping_sub(1) < chunk_table::MAX_KEY {
            let (lo, hi) = chunk_table::pack_at(&bytes[..n], pos, len);
            let h = chunk_table::hash(lo, hi);
            if VOCAB {
                if let Some(t) = self.chunk_table.get_h(lo, hi, h) {
                    s.out.push(t);
                    self.learned.put(lo, hi, h, &[t]);
                    return;
                }
            }
            let mut spilled = false;
            if let Some((ts, k)) = self.learned.get_6(lo, hi, h) {
                #[cfg(test)]
                perf::DYN_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k <= 6 {
                    s.out.extend_from_slice(&ts[..k]);
                    return;
                }
                spilled = k == chunk_table::SPILLED;
            }
            if s.dyn_cache.owned_by(self.uid) {
                let st = s.out.len();
                if spilled {
                    if let Some(ts) = s.dyn_cache.get(lo, hi) {
                        #[cfg(test)]
                        perf::DYN_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        s.out.extend_from_slice(ts);
                        return;
                    }
                    if self.spill.get_into(&bytes[pos..end], &mut s.out) {
                        let (out, dc) = (&s.out, &mut s.dyn_cache);
                        dc.put(lo, hi, &out[st..]);
                        return;
                    }
                }
                #[cfg(test)]
                perf::MERGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.process_chunk(&bytes[pos..end], s, Merge::Auto);
                let (out, dc) = (&s.out, &mut s.dyn_cache);
                let res = &out[st..];
                if !self.learned.put_6(lo, hi, h, res) {
                    dc.put(lo, hi, res);
                    let _ = self.spill.put(&bytes[pos..end], res);
                }
                return;
            }
        } else if len > chunk_table::MAX_KEY && !self.byte_fallback {
            // 16..=31 byte chunks (99.8% of long words): lock-free lazy 64B SharedLongTable
            // (zero RwLock, zero per-thread wipes, up to 11 inline tokens).
            if len <= chunk_table::MAX_LONG_KEY {
                let k = chunk_table::pack32_at(&bytes[..n], pos, len);
                let h = chunk_table::hash32(k);
                match self.long_table.get_into(k, h, &mut s.out) {
                    chunk_table::LongHit::Hit => return,
                    chunk_table::LongHit::Empty => {
                        let key = &bytes[pos..end];
                        let st = s.out.len();
                        #[cfg(test)]
                        perf::LONG_MERGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if self.process_long(bytes, pos, end, n, s) && !self.door.seen(h) {
                            return;
                        }
                        let (out, lc) = (&s.out, &mut s.long_cache);
                        let res = &out[st..];
                        if !self.long_table.put(k, h, res) {
                            let bh = chunk_table::hash_bytes(key);
                            lc.put_h(self.uid, key, bh, res);
                            let _ = self.spill.put_h(key, bh, res);
                        }
                        return;
                    }
                    chunk_table::LongHit::Spilled => {}
                }
            }
            // >31B or >11-token spilled long chunk: single hash across LongCache and SpillMap
            let key = &bytes[pos..end];
            let h = chunk_table::hash_bytes(key);
            if let Some(ts) = s.long_cache.get_h(self.uid, key, h) {
                s.out.extend_from_slice(ts);
                return;
            }
            let st = s.out.len();
            if self.spill.get_into_h(key, h, &mut s.out) {
                let (out, lc) = (&s.out, &mut s.long_cache);
                lc.put_h(self.uid, key, h, &out[st..]);
                return;
            }
            #[cfg(test)]
            perf::LONG_MERGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.process_long(bytes, pos, end, n, s) && !self.door.seen(h) {
                return;
            }
            let (out, lc) = (&s.out, &mut s.long_cache);
            lc.put_h(self.uid, key, h, &out[st..]);
            let _ = self.spill.put_h(key, h, &out[st..]);
            return;
        }
        self.emit(&bytes[pos..end], s, Merge::Auto);
    }

    /// Can one long document be split across threads? Hand-written SIMD BlockScan,
    /// streaming DeepSeek CJK, and zero-alloc SIMD SentencePiece all have proven
    /// exact boundary rules (`split_points` / `split_points_sp`).
    fn splittable(&self) -> bool {
        self.fast_pretok == FastPretok::BlockScan
            || (self.fast_pretok == FastPretok::Cjk && self.singleton_eow.is_none())
            || self.sp_fast_meta != SpFastMeta::None
            || (self.fast_pretok == FastPretok::Pipe
                && !self.byte_fallback
                && self.singleton_eow.is_none()
                && self.pretok_pipe.as_ref().is_some_and(|p| p.is_nl_letter_splittable()))
    }

    /// True when whole-document serial normalization can be deferred to parallel
    /// per-segment normalization inside workers (sound for pure NFC/NFD/NFKC/NFKD
    /// cut at `split_points` ASCII boundaries).
    #[inline(always)]
    fn parallel_unicode_norm(&self) -> bool {
        self.normalizer.is_unicode_only() && self.splittable() && self.sp_fast_meta == SpFastMeta::None
    }

    /// Proven-exact chunk boundaries for `SpFastMeta`: any `b[p] == b' '` preceded
    /// by `b[p - 1] != b' '` and not in `cross` starts a new chunk uncrossable by BPE.
    fn split_points_sp(b: &[u8], seg: usize, cross: &[u64; 4]) -> Vec<usize> {
        let n = b.len();
        let mut pts = vec![0usize];
        let mut target = seg;
        while target < n {
            let lim = (target + seg).min(n);
            let mut found = None;
            let mut i = target.max(1);
            while i < lim {
                if let Some(rel) = memchr::memchr(b' ', &b[i..lim]) {
                    let p = i + rel;
                    let prev = b[p - 1];
                    // Require ASCII `prev < 0x80` so a split never lands directly after a
                    // literal `'▁'` (`0xE2 0x96 0x81`) followed by `' '` (which becomes `"▁▁"`).
                    if prev < 0x80 && prev != b' ' && ((cross[(prev as usize) >> 6] >> (prev & 63)) & 1) == 0 {
                        found = Some(p);
                        break;
                    }
                    i = p + 1;
                } else {
                    break;
                }
            }
            match found {
                Some(p) => {
                    pts.push(p);
                    target = p + seg;
                }
                None => target = lim + 1,
            }
        }
        pts.push(n);
        pts
    }

    /// Positions `p` that are GUARANTEED chunk boundaries for every grammar
    /// (Word / Generic / CamelCase): `b[p-1] == '\n'` and `b[p]` is an ASCII
    /// letter. Proof sketch: the only chunks that can contain a '\n' are
    /// whitespace chunks (`\s*[\r\n]+` ends at the last newline of the run;
    /// `\s+(?!\S)` leaves the last ws char — here the '\n' — to a 1-char `\s+`
    /// chunk) and symbol runs with a `[\r\n]*`/`[\r\n/]*` tail, which stop at a
    /// letter. No letter-run prefix (`[^\r\n\p{L}\p{N}]?`, ` ?`) can be '\n'.
    /// So the chunk containing `p-1` ends exactly at `p`, and since every chunk
    /// scan only looks forward, the scan from `p` is independent of what came
    /// before. Returns [0, p1, p2, …, n], segments ~`seg` bytes.
    /// Proven-exact split points for DeepSeek CJK: `b[p-1] == '\n'` followed by
    /// ASCII alphanumeric OR a 3-byte CJK ideograph (`0xE4..=0xE9`, U+4000..U+9FFF),
    /// so pure Chinese/Japanese documents parallelize across all cores too!
    fn split_points_cjk(b: &[u8], seg: usize) -> Vec<usize> {
        let n = b.len();
        let mut pts = vec![0usize];
        let mut target = seg;
        while target < n {
            let lim = (target + seg).min(n);
            let mut found = None;
            let mut i = target.max(1) - 1;
            while i + 1 < lim {
                if let Some(rel) = memchr::memchr(b'\n', &b[i..lim - 1]) {
                    let p = i + rel + 1;
                    let c = b[p];
                    if c.is_ascii_alphanumeric() || (0xE4..=0xE9).contains(&c) {
                        found = Some(p);
                        break;
                    }
                    i = p;
                } else {
                    break;
                }
            }
            match found {
                Some(p) => {
                    pts.push(p);
                    target = p + seg;
                }
                None => target = lim + 1,
            }
        }
        pts.push(n);
        pts
    }

    /// Exact cut points for one long document. Only BlockScan (`block`) allows
    /// block_cut and letter_cut; every pipeline also cuts before an ASCII letter
    /// that follows '\n'. For deferred Unicode normalization (`unicode`) the byte
    /// after the letter must be ASCII or absent to rule out combining marks.
    /// `isolated`: each segment is encoded on its own (pre-tokenizer pipelines),
    /// so a newline cut is exact only after a lone '\n' (`pretok_pipe::nl_letter_cut`);
    /// BlockScan segments scan the whole buffer and keep their look-ahead.
    fn split_points(b: &[u8], seg: usize, block: bool, unicode: bool, isolated: bool) -> Vec<usize> {
        let n = b.len();
        let mut pts = vec![0usize];
        let mut target = seg;
        while target < n {
            let lim = (target + seg).min(n);
            let mut found = if block { block_cut(b, target.max(1), lim) } else { None };
            if block && found.is_none() {
                found = letter_cut(b, target, lim, !unicode);
            }
            let mut i = target.max(1) - 1;
            while found.is_none() && i + 1 < lim {
                if let Some(rel) = memchr::memchr(b'\n', &b[i..lim - 1]) {
                    let p = i + rel + 1;
                    let nl_cut = if isolated { pretok_pipe::nl_letter_cut(b, p) } else { b[p].is_ascii_alphabetic() };
                    if nl_cut && (!unicode || p + 1 == n || b[p + 1] < 0x80) {
                        found = Some(p);
                        break;
                    }
                    i = p;
                } else {
                    break;
                }
            }
            match found {
                Some(p) => {
                    pts.push(p);
                    target = p + seg;
                }
                None => target = lim + 1,
            }
        }
        pts.push(n);
        pts
    }

    /// Encode one long document in parallel segments (state-machine path only).
    fn encode_split(&self, text: &str) -> Vec<u32> {
        self.encode_direct(&[text], 0, true).0
    }

    /// Run `f` on this thread's warm Scratch (claimed for this tokenizer), or on a
    /// fresh one if the thread-local is already borrowed (re-entrant rayon steal).
    #[inline]
    fn with_scratch<R>(&self, f: impl FnOnce(&mut Scratch) -> R) -> R {
        SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut g) => {
                g.dyn_cache.claim(self.uid);
                g.long_cache.claim(self.uid);
                f(&mut g)
            }
            Err(_) => f(&mut Scratch::default()),
        })
    }

    /// [`Self::with_scratch`] for the buffers alone (decoding): the caches stay
    /// with the tokenizer that has them.
    #[inline]
    fn with_buffers<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
        SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut g) => f(&mut g),
            Err(_) => f(&mut Scratch::default()),
        })
    }

    /// The batch engine behind every multi-document / large-document path.
    ///
    /// Work items are whole documents, or — for long documents on the
    /// state-machine path — segments cut at PROVEN chunk boundaries (see
    /// `split_points`). Consecutive items are grouped into tasks of at least
    /// TASK_BYTES of input, and each task encodes into ONE contiguous buffer
    /// (no per-document Vec, no per-document free). Tasks run on rayon (GIL
    /// released by the caller); the caller then scatters the task buffers into
    /// its destination in parallel. Output is identical to per-document
    /// `encode_one`, in document order.
    /// Split a batch into work items (whole documents, or proven-boundary
    /// segments of long ones) grouped into tasks of >= TASK_BYTES of input.
    /// Returns (normalized docs, items (doc, start, end, is_segment), tasks
    /// (first item, end item, bytes)).
    #[allow(clippy::type_complexity)]
    fn plan<'t>(
        &self,
        texts: &[Src<'t>],
        num_threads: usize,
    ) -> (Vec<std::borrow::Cow<'t, [u8]>>, Vec<(u32, usize, usize, bool)>, Vec<(usize, usize, usize)>) {
        use std::borrow::Cow;
        let splittable = self.splittable();
        let to_bytes = |c: Cow<'t, str>| -> Cow<'t, [u8]> {
            match c {
                Cow::Borrowed(s) => Cow::Borrowed(s.as_bytes()),
                Cow::Owned(s) => Cow::Owned(s.into_bytes()),
            }
        };
        let as_str = |t: &Src<'t>| -> &'t str {
            match *t {
                Src::Str(s) => s,
                Src::Raw(_) | Src::Wide(_) => unreachable!("unvalidated bytes/wide reach plan() only without a normalizer"),
            }
        };
        let defer_norm = self.parallel_unicode_norm();
        let norm: Vec<Cow<'t, [u8]>> = if self.normalizer.is_identity() || self.sp_fast_meta != SpFastMeta::None || defer_norm {
            texts
                .iter()
                .map(|t| {
                    Cow::Borrowed(match *t {
                        Src::Str(s) => s.as_bytes(),
                        Src::Raw(b) => b,
                        Src::Wide(_) => &[],
                    })
                })
                .collect()
        } else {
            // quick-check is ~free on ASCII; only rare runs allocate
            if num_threads == 1 || !parallel_ok() {
                texts.iter().map(|t| to_bytes(self.normalize(as_str(t)))).collect()
            } else {
                texts.par_iter().with_min_len(64).map(|t| to_bytes(self.normalize(as_str(t)))).collect()
            }
        };
        // Work-unit size: ~64 tasks per thread, between 64 KiB and 1 MiB. Bigger
        // units cut per-task overhead (hand-off, offset look-back, parking):
        // 2 GB on 14 threads, 64 KiB -> 1 MiB units: +9%; smaller inputs keep
        // enough tasks to balance. Below about 512 KiB per thread the units get
        // smaller too, so that there is one for every thread.
        let total: usize = texts
            .iter()
            .zip(&norm)
            .map(|(t, d)| match *t {
                Src::Wide(w) => w.len,
                _ => d.len(),
            })
            .sum();
        let nt = Self::threads_for(num_threads);
        let default_unit = (total / (nt * 64)).clamp(1 << 16, 1 << 20);
        let default_unit = if nt == 1 { default_unit } else { default_unit.min((total / (nt * 8)).max(1 << 13)) };
        #[cfg(test)]
        let unit = std::env::var("TT_SEG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_unit);
        #[cfg(not(test))]
        let unit = default_unit;
        let (seg_bytes, task_bytes) = (unit, unit);
        let split_min = SPLIT_MIN.min(4 * unit);
        let mut items: Vec<(u32, usize, usize, bool)> = Vec::with_capacity(texts.len());
        for (i, (t, d)) in texts.iter().zip(&norm).enumerate() {
            if let Src::Wide(w) = *t {
                if splittable && w.len >= split_min {
                    let pts = w.split_points(seg_bytes);
                    for win in pts.windows(2) {
                        items.push((i as u32, win[0], win[1], true));
                    }
                } else {
                    items.push((i as u32, 0, w.len, false));
                }
                continue;
            }
            let b: &[u8] = d;
            if splittable && b.len() >= split_min {
                if self.sp_fast_meta != SpFastMeta::None {
                    let pts = Self::split_points_sp(b, seg_bytes, &self.sp_cross_prev);
                    for w in pts.windows(2) {
                        items.push((i as u32, w[0], w[1], true));
                    }
                } else if self.fast_pretok == FastPretok::Cjk && !defer_norm {
                    let pts = Self::split_points_cjk(b, seg_bytes);
                    for w in pts.windows(2) {
                        items.push((i as u32, w[0], w[1], true));
                    }
                } else {
                    let pts = Self::split_points(
                        b,
                        seg_bytes,
                        self.fast_pretok == FastPretok::BlockScan,
                        defer_norm,
                        self.fast_pretok == FastPretok::Pipe,
                    );
                    for w in pts.windows(2) {
                        items.push((i as u32, w[0], w[1], true));
                    }
                }
            } else {
                items.push((i as u32, 0, b.len(), false));
            }
        }
        let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
        let (mut st, mut acc) = (0usize, 0usize);
        for (k, it) in items.iter().enumerate() {
            acc += it.2 - it.1;
            if acc >= task_bytes {
                tasks.push((st, k + 1, acc));
                st = k + 1;
                acc = 0;
            }
        }
        if st < items.len() {
            tasks.push((st, items.len(), acc));
        }
        (norm, items, tasks)
    }

    /// Encode one item into `s.out` (appends). An item of an unvalidated
    /// document is validated first (it is about to be read anyway); false if it
    /// is not valid UTF-8. Cuts are at ASCII or verified character boundaries, so
    /// the document is valid iff every item is.
    #[inline]
    fn encode_item(&self, norm: &[std::borrow::Cow<'_, [u8]>], trusted: &[bool], item: (u32, usize, usize, bool), s: &mut Scratch) -> bool {
        let (doc, a, b, seg) = item;
        let d: &[u8] = &norm[doc as usize];
        if !trusted[doc as usize] && simdutf8::basic::from_utf8(&d[a..b]).is_err() {
            return false;
        }
        if self.sp_fast_meta != SpFastMeta::None {
            if seg {
                // SAFETY: split_points_sp splits strictly before ASCII `' '`, and
                // non-trusted bytes were validated above; `b` has no literal `'▁'`.
                let sub = unsafe { std::str::from_utf8_unchecked(&d[a..b]) };
                let ok = self.encode_sp_fast(sub, a == 0, a == 0, s);
                debug_assert!(ok);
            } else {
                // SAFETY: trusted (from a str) or validated just above (whole doc).
                let whole = unsafe { std::str::from_utf8_unchecked(d) };
                self.encode_into(whole, Merge::Auto, true, s);
            }
            return true;
        }
        if self.fast_pretok == FastPretok::Cjk && self.singleton_eow.is_none() {
            if self.parallel_unicode_norm() {
                let sub = unsafe { std::str::from_utf8_unchecked(&d[a..b]) };
                let norm_sub = self.normalizer.apply(sub);
                match norm_sub {
                    std::borrow::Cow::Borrowed(_) => self.encode_cjk_range(d, a, b, s),
                    std::borrow::Cow::Owned(ns) => self.encode_cjk_range(ns.as_bytes(), 0, ns.len(), s),
                }
            } else if seg {
                self.encode_cjk_range(d, a, b, s);
            } else {
                self.encode_cjk_range(d, 0, d.len(), s);
            }
            return true;
        }
        if self.fast_pretok == FastPretok::Pipe
            && !self.byte_fallback
            && self.singleton_eow.is_none()
            && self.pretok_pipe.as_ref().is_some_and(|p| p.is_slice_only())
        {
            let pipe = self.pretok_pipe.as_ref().unwrap();
            let sub = unsafe { std::str::from_utf8_unchecked(&d[a..b]) };
            if self.parallel_unicode_norm() {
                let norm_sub = self.normalizer.apply(sub);
                self.encode_pipe_piped(norm_sub.as_ref(), pipe, s);
            } else {
                self.encode_pipe_piped(sub, pipe, s);
            }
            return true;
        }
        if self.parallel_unicode_norm() {
            // SAFETY: trusted or validated immediately above; `split_points`
            // cuts strictly on ASCII char boundaries.
            let sub = unsafe { std::str::from_utf8_unchecked(&d[a..b]) };
            let norm_sub = self.normalizer.apply(sub);
            if seg {
                match norm_sub {
                    std::borrow::Cow::Borrowed(_) => self.encode_range(d, a, b, s),
                    std::borrow::Cow::Owned(ns) => self.encode_range(ns.as_bytes(), 0, ns.len(), s),
                }
            } else {
                self.encode_into_norm(norm_sub.as_ref(), Merge::Auto, true, s);
            }
            return true;
        }
        if seg {
            self.encode_range(d, a, b, s);
        } else {
            // SAFETY: trusted (from a str) or validated just above (whole doc).
            self.encode_into_norm(unsafe { std::str::from_utf8_unchecked(d) }, Merge::Auto, true, s);
        }
        true
    }

    /// The batch engine: one flat output in document order, plus tokens per
    /// document. Written directly into the final buffer with a single-pass
    /// "decoupled look-back" scheme (as in GPU prefix sums):
    ///
    /// * worker threads take tasks IN ORDER from an atomic counter and encode
    ///   each into their own reused scratch buffer (warm cache, no new pages);
    /// * a finished task publishes its token count, then finds its output
    ///   offset by walking back over its predecessors (started earlier, so
    ///   normally already done): the nearest inclusive prefix plus the counts in
    ///   between; it publishes its own inclusive prefix and copies its tokens
    ///   straight into the final buffer;
    /// * if a predecessor is still running past a short spin, the task stashes
    ///   its tokens and moves on; stashed tasks are placed at the end.
    ///
    /// No per-task allocations, no second full-size buffer, no gather pass. The
    /// final buffer is sized by an estimate (tokens <= bytes / 2 + slack); if a
    /// pathological input exceeds it, the output is assembled exactly anyway.
    /// `want_output = false` only counts (no output buffer at all).
    /// Whether non-ASCII Python `str` items can be stream-transcoded in per-worker
    /// L1/L2 scratch without touching `PyObject_Malloc` or mutating the strings.
    #[inline]
    fn stream_wide_ok(&self, sep: Option<&[u8]>) -> bool {
        sep.is_none() && self.normalizer.is_identity() && self.items_pipe_ok()
    }

    /// Encode one macro-chunk `chunk` split on `sep` in a single streaming pass
    /// through the 256-chunk pipeline (zero up-front `split_on` or `plan()`).
    /// Appends tokens to `s.out`, pushes one token count per doc to `doc_counts`,
    /// and returns `Some(first_bad_local_doc)` if any unvalidated doc is not UTF-8.
    #[allow(clippy::too_many_arguments)]
    fn encode_sep_macro<const WANT_OUTPUT: bool>(
        &self,
        chunk: &[u8],
        sep: &[u8],
        finder: &memchr::memmem::Finder<'_>,
        trusted: bool,
        s: &mut Scratch,
        segs: &mut Vec<(usize, usize, usize, usize, usize, usize)>,
        doc_counts: &mut Vec<usize>,
    ) -> Option<usize> {
        #[cfg(target_arch = "x86_64")]
        if Self::wide_on() {
            return self.encode_sep_wide::<WANT_OUTPUT>(chunk, sep, finder, trusted, s, doc_counts);
        }
        const CAP: usize = 256;
        let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); CAP + blockscan::SCAN_SLACK + X86_PF_DIST];
        let mut ends = [0u32; CAP + blockscan::SCAN_SLACK];
        segs.clear();
        let mut cnt = 0usize;
        let mut view = self.learned.view();
        let mut lview = self.long_table.view();
        let flush = |buf: &mut [std::mem::MaybeUninit<PipeRec>],
                     total: usize,
                     ends: &[u32],
                     segs: &[(usize, usize, usize, usize, usize, usize)],
                     s: &mut Scratch,
                     doc_counts: &mut [usize],
                     view: chunk_table::View<'_, 3>,
                     lview: chunk_table::LongView<'_>| {
            if segs.is_empty() {
                return;
            }
            Self::prime_pipe_prefetch(buf, total);
            let buf = buf.as_ptr() as *const PipeRec;
            if !WANT_OUTPUT {
                for &(slo, shi, di, first_a, ds, de) in segs {
                    let n = self.flush_seg_count(
                        buf,
                        ends,
                        slo,
                        shi,
                        first_a,
                        || &chunk[ds..de],
                        s,
                        view,
                        lview,
                    );
                    doc_counts[di] += n;
                }
                return;
            }
            s.out.reserve(6 * total + 16);
            let mut base_out = s.out.as_mut_ptr();
            let mut wp = unsafe { base_out.add(s.out.len()) };
            for &(slo, shi, di, first_a, ds, de) in segs {
                let n = self.flush_seg_into(
                    buf,
                    ends,
                    slo,
                    shi,
                    total,
                    first_a,
                    || &chunk[ds..de],
                    s,
                    &mut base_out,
                    &mut wp,
                    view,
                    lview,
                );
                doc_counts[di] += n;
            }
            unsafe { s.out.set_len(wp.offset_from(base_out) as usize) };
        };
        let mut p = 0usize;
        let mut bad_local: Option<usize> = None;
        let n = chunk.len();
        let k = sep.len();
        let sep1 = if k == 1 { Some(sep[0]) } else { None };
        loop {
            let m = match sep1 {
                Some(b0) => memchr::memchr(b0, &chunk[p..]),
                None => finder.find(&chunk[p..]),
            };
            let doc_end = match m {
                Some(rel) => p + rel,
                None => n,
            };
            let di = doc_counts.len();
            doc_counts.push(0);
            let doc_len = doc_end - p;
            if doc_len != 0 {
                let avail = &chunk[p..];
                let doc = &avail[..doc_len];
                if doc_len > u32::MAX as usize {
                    if !trusted && simdutf8::basic::from_utf8(doc).is_err() {
                        if bad_local.is_none() {
                            bad_local = Some(di);
                        }
                    } else {
                        flush(&mut buf, cnt, &ends[..cnt], segs, s, doc_counts, view, lview);
                        cnt = 0;
                        segs.clear();
                        let before = s.out.len();
                        self.encode_range(doc, 0, doc_len, s);
                        doc_counts[di] += s.out.len() - before;
                    }
                } else {
                    let mut scan = blockscan::Scan::new_checked(0, !trusted);
                    let mut a = 0usize;
                    loop {
                        if cnt == 0 {
                            view = self.learned.view();
                            lview = self.long_table.view();
                        }
                        let k1 = scan.fill_in(self.kind, avail, doc_len, doc_len, &mut ends, cnt, CAP);
                        if k1 == cnt {
                            break;
                        }
                        let first_a = a;
                        // Pass `avail` (the full macro-chunk tail) so `pack_wide_any`
                        // reads 16 bytes directly without calling `pack_tail` on the
                        // last 16 bytes of every short document!
                        a = Self::fill_recs(avail, &ends, cnt, k1, a, buf.as_mut_ptr(), view, lview);
                        segs.push((cnt, k1, di, first_a, p, doc_end));
                        cnt = k1;
                        if cnt >= CAP {
                            flush(&mut buf, cnt, &ends[..cnt], segs, s, doc_counts, view, lview);
                            cnt = 0;
                            segs.clear();
                        }
                        if a >= doc_len {
                            break;
                        }
                    }
                    if !scan.finish_utf8(doc, doc_len) {
                        if bad_local.is_none() {
                            bad_local = Some(di);
                        }
                        break;
                    }
                }
            }
            match m {
                Some(_) => p = doc_end + k,
                None => break,
            }
        }
        flush(&mut buf, cnt, &ends[..cnt], segs, s, doc_counts, view, lview);
        bad_local
    }

    /// Single-pass fused separator split + encode for one large buffer `raw`.
    /// Cuts `raw` into ~1 MiB macro-chunks at proven non-overlapping separator
    /// positions in ~0.05 ms, then each worker splits and encodes its macro-chunk
    /// in one L1/L2 pass (no up-front full-buffer `split_on`, no 250K `plan()`).
    fn encode_fused_sep_t<O: OutTok>(
        &self,
        raw: &[u8],
        sep: &[u8],
        trusted: bool,
        num_threads: usize,
        want_output: bool,
    ) -> Result<(Vec<O>, Vec<usize>), BadInput> {
        use std::sync::atomic::{AtomicUsize, Ordering::*};
        let n = raw.len();
        let k = sep.len();
        let nt = if num_threads == 0 { rayon::current_num_threads() } else { num_threads.min(1024) }.max(1);
        if nt <= 1 || !parallel_ok() {
            let mut doc_counts = Vec::new();
            let mut bad_local = None;
            let out = self.with_scratch(|s| {
                let saved = std::mem::take(&mut s.out);
                if want_output {
                    let cap = n / 2 + 16;
                    s.out.reserve(cap);
                    chunk_table::advise_hugepage(s.out.as_mut_ptr() as *mut u8, cap * 4);
                }
                let finder = memchr::memmem::Finder::new(sep);
                let mut segs = Vec::with_capacity(64);
                bad_local = if want_output {
                    self.encode_sep_macro::<true>(raw, sep, &finder, trusted, s, &mut segs, &mut doc_counts)
                } else {
                    self.encode_sep_macro::<false>(raw, sep, &finder, trusted, s, &mut segs, &mut doc_counts)
                };
                std::mem::replace(&mut s.out, saved)
            });
            if let Some(di) = bad_local {
                return Err(BadInput::Bytes(di));
            }
            if !want_output {
                return Ok((Vec::new(), doc_counts));
            }
            return Ok((O::from_u32(out), doc_counts));
        }

        // Partition `raw` into coarse macro-chunks at proven `bytes.split` cuts.
        let border_free = (1..k).all(|j| !sep[j..].starts_with(&sep[..k - j]));
        let finder = memchr::memmem::Finder::new(sep);
        let unit = (n / (nt * 16)).clamp(256 << 10, 2 << 20);
        let mut macros: Vec<(usize, usize)> = Vec::with_capacity(n / unit + 2);
        let mut cur = 0usize;
        while cur + unit < n {
            let mut search = cur + unit;
            let search_lim = (cur + 2 * unit).min(n);
            let mut cut = None;
            while search < search_lim {
                match finder.find(&raw[search..]) {
                    Some(rel) => {
                        let m = search + rel;
                        if border_free || m == 0 || !sep.contains(&raw[m - 1]) {
                            cut = Some(m);
                            break;
                        }
                        search = m + 1;
                    }
                    None => break,
                }
            }
            match cut {
                Some(m) => {
                    macros.push((cur, m));
                    cur = m + k;
                }
                None => break,
            }
        }
        macros.push((cur, n));
        let ntask = macros.len();
        if ntask <= 1 {
            // Very rare: single huge document with no safe separator cuts -> fall back
            // to `encode_src_t` so `split_points` can find safe in-document cuts.
            let docs: Vec<Src<'_>> = split_on(raw, sep, num_threads)
                .into_iter()
                .map(|(a, b)| {
                    if trusted {
                        Src::Str(unsafe { std::str::from_utf8_unchecked(&raw[a..b]) })
                    } else {
                        Src::Raw(&raw[a..b])
                    }
                })
                .collect();
            return self.encode_src_t::<O>(&docs, num_threads, want_output);
        }

        let macro_doc_counts: Vec<std::sync::Mutex<Vec<usize>>> =
            (0..ntask).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let macro_bad: Vec<AtomicUsize> = (0..ntask).map(|_| AtomicUsize::new(usize::MAX)).collect();
        let out = self.run_decoupled_tasks::<O, Vec<(usize, usize, usize, usize, usize, usize)>>(
            ntask,
            n * 2 / 3 + 4096,
            num_threads,
            nt,
            want_output,
            || Vec::with_capacity(64),
            |k, s, segs| {
                let (lo, hi) = macros[k];
                let mut lcounts = Vec::with_capacity(((hi - lo) >> 9).clamp(16, 4096));
                let bad_opt = if want_output {
                    self.encode_sep_macro::<true>(&raw[lo..hi], sep, &finder, trusted, s, segs, &mut lcounts)
                } else {
                    self.encode_sep_macro::<false>(&raw[lo..hi], sep, &finder, trusted, s, segs, &mut lcounts)
                };
                if let Some(bl) = bad_opt {
                    macro_bad[k].store(bl, Relaxed);
                }
                *macro_doc_counts[k].lock().unwrap_or_else(|e| e.into_inner()) = lcounts;
            },
        );
        // Stitch exact per-doc counts & check earliest UTF-8 error across macro-chunks.
        let mut total_docs = 0usize;
        let mut first_bad: Option<usize> = None;
        let parts: Vec<Vec<usize>> = macro_doc_counts
            .into_iter()
            .enumerate()
            .map(|(k, m)| {
                let v = m.into_inner().unwrap_or_else(|e| e.into_inner());
                let b = macro_bad[k].load(Relaxed);
                if b != usize::MAX && first_bad.is_none() {
                    first_bad = Some(total_docs + b);
                }
                total_docs += v.len();
                v
            })
            .collect();
        if let Some(di) = first_bad {
            return Err(BadInput::Bytes(di));
        }
        let mut doc_counts = Vec::with_capacity(total_docs);
        for v in parts {
            doc_counts.extend_from_slice(&v);
        }
        Ok((out, doc_counts))
    }

    /// `wide`: `wide_args(texts)` (UTF-8 copies of the non-ASCII `str` items),
    /// or empty when `stream_wide` is true (streaming L1/L2 WideStr transcoding).
    fn encode_batch_sep_t<O: OutTok>(
        &self,
        texts: &[TextArg],
        wide: &WideCopies,
        stream_wide: bool,
        num_threads: usize,
        want_output: bool,
        sep: Option<&[u8]>,
    ) -> Result<(Vec<O>, Vec<usize>), Result<BadInput, PyErr>> {
        if stream_wide {
            let src = texts_as_src_stream(texts);
            return self.encode_src_t::<O>(&src, num_threads, want_output).map_err(Ok);
        }
        let allow_raw = self.normalizer.is_identity() || self.parallel_unicode_norm();
        let src = texts_as_src(texts, wide, allow_raw).map_err(Err)?;
        // Single-pass fused separator split + encode for one large buffer.
        if let Some(sep) = sep {
            if sep.is_empty() {
                return Err(Err(PyValueError::new_err("separator must not be empty")));
            }
            if src.len() == 1 && self.normalizer.is_identity() && self.items_pipe_ok() {
                let (raw, trusted) = match src[0] {
                    Src::Str(s) => {
                        if std::str::from_utf8(sep).is_err() {
                            return Err(Err(PyValueError::new_err("separator must be valid UTF-8 for str inputs")));
                        }
                        (s.as_bytes(), true)
                    }
                    Src::Raw(b) => (b, false),
                    Src::Wide(_) => unreachable!(),
                };
                if raw.len() >= 1 << 18 {
                    return self.encode_fused_sep_t::<O>(raw, sep, trusted, num_threads, want_output).map_err(Ok);
                }
            }
        }
        let src = match sep {
            Some(sep) => {
                let mut docs = Vec::new();
                for t in &src {
                    match *t {
                        Src::Str(s) => {
                            if std::str::from_utf8(sep).is_err() {
                                return Err(Err(PyValueError::new_err("separator must be valid UTF-8 for str inputs")));
                            }
                            docs.extend(split_on(s.as_bytes(), sep, num_threads).into_iter().map(|(a, b)| Src::Str(unsafe { std::str::from_utf8_unchecked(&s.as_bytes()[a..b]) })));
                        }
                        Src::Raw(b) => docs.extend(split_on(b, sep, num_threads).into_iter().map(|(a, e)| Src::Raw(&b[a..e]))),
                        Src::Wide(_) => unreachable!(),
                    }
                }
                docs
            }
            None => src,
        };
        self.encode_src_t::<O>(&src, num_threads, want_output).map_err(Ok)
    }

    fn encode_direct<T: AsRef<str> + Sync>(&self, texts: &[T], num_threads: usize, want_output: bool) -> (Vec<u32>, Vec<usize>) {
        let src: Vec<Src<'_>> = texts.iter().map(|t| Src::Str(t.as_ref())).collect();
        self.encode_src(&src, num_threads, want_output).expect("str inputs are valid UTF-8")
    }

    /// The batch engine over `Src` inputs.
    fn encode_src(&self, texts: &[Src<'_>], num_threads: usize, want_output: bool) -> Result<(Vec<u32>, Vec<usize>), BadInput> {
        self.encode_src_t::<u32>(texts, num_threads, want_output)
    }

    fn encode_src_t<O: OutTok>(&self, texts: &[Src<'_>], num_threads: usize, want_output: bool) -> Result<(Vec<O>, Vec<usize>), BadInput> {
        self.encode_src_after(texts, &[], num_threads, want_output)
    }

    /// Put more tokens into the end of `out`. `parts` are its last parts, the
    /// last one first: how many tokens, and the one to put behind them. There
    /// are `more` of those.
    fn put_after(out: &mut Vec<u32>, more: usize, parts: impl Iterator<Item = (usize, Option<u32>)>) {
        let mut from = out.len();
        let mut to = from + more;
        out.resize(to, 0);
        for (n, id) in parts {
            if from == to {
                break;
            }
            if let Some(id) = id {
                to -= 1;
                out[to] = id;
            }
            out.copy_within(from - n..from, to - n);
            (from, to) = (from - n, to - n);
        }
    }

    /// [`Self::encode_src_t`] with the token `after[i]` behind those of text
    /// `i`, for the first `after.len()` texts. The counts are without them.
    fn encode_src_after<O: OutTok>(&self, texts: &[Src<'_>], after: &[u32], num_threads: usize, want_output: bool) -> Result<(Vec<O>, Vec<usize>), BadInput> {
        use std::sync::atomic::{AtomicUsize, Ordering::*};
        let defer_norm = self.parallel_unicode_norm();
        let (norm, items, tasks) = self.plan(texts, num_threads);
        let trusted: Vec<bool> = texts
            .iter()
            .map(|t| matches!(t, Src::Str(_) | Src::Wide(_)) || (!self.normalizer.is_identity() && !defer_norm))
            .collect();
        let bad_doc = AtomicUsize::new(usize::MAX);
        let bad_wide = AtomicUsize::new(usize::MAX);
        let ntask = tasks.len();
        let mut doc_counts = vec![0usize; texts.len()];
        let nt = if num_threads == 0 { rayon::current_num_threads() } else { num_threads.min(1024) };
        let piped = self.items_pipe_ok();
        let likely = {
            let len: usize = tasks.iter().map(|t| t.2).sum();
            let wide = |t: &Src<'_>| if let Src::Wide(w) = t { w.len } else { 0 };
            Self::likely_tokens(len, len + 3 * texts.iter().map(wide).sum::<usize>())
        };

        if nt <= 1 || ntask <= 1 || !parallel_ok() {
            // serial: encode straight into the output (zero-copy for u32!)
            let out = self.with_scratch(|s| {
                let saved = std::mem::take(&mut s.out);
                if want_output {
                    let cap = likely / 4 * 3 + 16;
                    s.out.reserve(cap);
                    chunk_table::advise_hugepage(s.out.as_mut_ptr() as *mut u8, cap * 4);
                }
                if piped {
                    let mut ic: Vec<u32> = Vec::new();
                    for &(x, y, _) in &tasks {
                        ic.clear();
                        ic.resize(y - x, 0);
                        if want_output {
                            self.encode_items_piped::<true>(
                                texts,
                                &norm,
                                &trusted,
                                &items[x..y],
                                s,
                                &mut ic,
                                &mut |d| { bad_doc.fetch_min(d as usize, Relaxed); },
                                &mut |d| { bad_wide.fetch_min(d as usize, Relaxed); },
                            );
                        } else {
                            self.encode_items_piped::<false>(
                                texts,
                                &norm,
                                &trusted,
                                &items[x..y],
                                s,
                                &mut ic,
                                &mut |d| { bad_doc.fetch_min(d as usize, Relaxed); },
                                &mut |d| { bad_wide.fetch_min(d as usize, Relaxed); },
                            );
                        }
                        for (ii, &c) in ic.iter().enumerate() {
                            doc_counts[items[x + ii].0 as usize] += c as usize;
                        }
                        if !want_output {
                            s.out.clear();
                        }
                    }
                } else {
                    for &it in &items {
                        let before = s.out.len();
                        if !self.encode_item(&norm, &trusted, it, s) {
                            bad_doc.fetch_min(it.0 as usize, Relaxed);
                        }
                        doc_counts[it.0 as usize] += s.out.len() - before;
                        if !want_output {
                            s.out.clear();
                        }
                    }
                }
                if want_output && !after.is_empty() {
                    let parts = doc_counts.iter().enumerate().rev();
                    Self::put_after(&mut s.out, after.len(), parts.map(|(d, &n)| (n, after.get(d).copied())));
                }
                std::mem::replace(&mut s.out, saved)
            });
            let bw = bad_wide.load(Relaxed);
            if bw != usize::MAX {
                return Err(BadInput::Wide(bw));
            }
            let bad = bad_doc.load(Relaxed);
            if bad != usize::MAX {
                return Err(BadInput::Bytes(bad));
            }
            if !want_output {
                return Ok((Vec::new(), doc_counts));
            }
            return Ok((O::from_u32(out), doc_counts));
        }

        struct IcPtr(*mut u32);
        // SAFETY: tasks write disjoint `x..y` item ranges through `ic_ptr`.
        unsafe impl Sync for IcPtr {}
        impl IcPtr {
            fn get(&self) -> *mut u32 { self.0 }
        }
        let mut item_counts = vec![0u32; items.len()];
        let ic_ptr = IcPtr(item_counts.as_mut_ptr());
        let out = self.run_decoupled_tasks::<O, ()>(
            ntask,
            likely + after.len() + 4096,
            num_threads,
            nt,
            want_output,
            || (),
            |k, s, _| {
                let (x, y, _) = tasks[k];
                if piped {
                    // SAFETY: items x..y belong to task k only.
                    let ic = unsafe { std::slice::from_raw_parts_mut(ic_ptr.get().add(x), y - x) };
                    if want_output {
                        self.encode_items_piped::<true>(
                            texts,
                            &norm,
                            &trusted,
                            &items[x..y],
                            s,
                            ic,
                            &mut |d| { bad_doc.fetch_min(d as usize, Relaxed); },
                            &mut |d| { bad_wide.fetch_min(d as usize, Relaxed); },
                        );
                    } else {
                        self.encode_items_piped::<false>(
                            texts,
                            &norm,
                            &trusted,
                            &items[x..y],
                            s,
                            ic,
                            &mut |d| { bad_doc.fetch_min(d as usize, Relaxed); },
                            &mut |d| { bad_wide.fetch_min(d as usize, Relaxed); },
                        );
                    }
                } else {
                    for (ii, &it) in items[x..y].iter().enumerate() {
                        let before = s.out.len();
                        if !self.encode_item(&norm, &trusted, it, s) {
                            bad_doc.fetch_min(it.0 as usize, Relaxed);
                        }
                        // SAFETY: item x+ii belongs to task k only.
                        unsafe { *ic_ptr.get().add(x + ii) = (s.out.len() - before) as u32 };
                    }
                }
                if want_output && !after.is_empty() {
                    // behind the last item of a text
                    let id = |i: usize| {
                        let d = items[i].0;
                        after.get(d as usize).copied().filter(|_| items.get(i + 1).is_none_or(|it| it.0 != d))
                    };
                    let more = (x..y).filter(|&i| id(i).is_some()).count();
                    // SAFETY: as above
                    let n = |i: usize| unsafe { *ic_ptr.get().add(i) } as usize;
                    Self::put_after(&mut s.out, more, (x..y).rev().map(|i| (n(i), id(i))));
                }
            },
        );
        for (k, it) in items.iter().enumerate() {
            doc_counts[it.0 as usize] += item_counts[k] as usize;
        }
        let bw = bad_wide.load(Relaxed);
        if bw != usize::MAX {
            return Err(BadInput::Wide(bw));
        }
        let bad = bad_doc.load(Relaxed);
        if bad != usize::MAX {
            return Err(BadInput::Bytes(bad));
        }
        Ok((out, doc_counts))
    }

    /// DeepSeek CJK streaming 256-chunk pipelined encoder over `bytes[start..stop]`
    /// (Merge::Auto, no EOW suffix). Single-pass zero-alloc `cjk::CjkScan` feeding
    /// the same `fill_recs` / `flush_recs` L1-prefetched `SharedTable`+`SharedLongTable`
    /// pipeline as `BlockScan`.
    fn encode_cjk_range(&self, bytes: &[u8], start: usize, stop: usize, s: &mut Scratch) {
        let n = bytes.len();
        if stop <= start {
            return;
        }
        if stop - start >= 512 && n <= u32::MAX as usize {
            const CAP: usize = 256;
            let mut ends = [0u32; CAP + blockscan::SCAN_SLACK];
            let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); CAP + blockscan::SCAN_SLACK + X86_PF_DIST];
            let mut scan = cjk::CjkScan::new(start);
            let mut a = start;
            loop {
                let k = scan.fill(bytes, stop, &mut ends, 0, CAP);
                if k == 0 {
                    break;
                }
                let view = self.learned.view();
                let lview = self.long_table.view();
                let first_a = a;
                a = Self::fill_recs(bytes, &ends, 0, k, a, buf.as_mut_ptr(), view, lview);
                Self::prime_pipe_prefetch(&mut buf, k);
                self.flush_recs(bytes, n, buf.as_ptr() as *const PipeRec, k, &ends[..k], first_a, s, view, lview);
            }
            return;
        }
        if n <= u32::MAX as usize {
            let mut ends = [0u32; 64];
            let mut scan = cjk::CjkScan::new(start);
            let mut a = start;
            loop {
                let k = scan.fill(bytes, stop, &mut ends, 0, 64);
                if k == 0 {
                    break;
                }
                for &e in &ends[..k] {
                    let eu = e as usize;
                    self.emit_chunk(bytes, a, eu, n, s);
                    a = eu;
                }
            }
            return;
        }
        // > 4 GiB fallback
        let sub = unsafe { std::str::from_utf8_unchecked(&bytes[start..stop]) };
        let mut cur = std::mem::take(&mut s.cjk_cur);
        let mut nxt = std::mem::take(&mut s.cjk_nxt);
        cjk::chunk_ranges(sub, &mut cur, &mut nxt);
        for &(ps, pe) in &cur {
            self.emit_chunk(bytes, start + ps, start + pe, n, s);
        }
        s.cjk_cur = cur;
        s.cjk_nxt = nxt;
    }

    /// DeepSeek path: 1-pass streaming chunker + 256-deep pipelined `SharedTable`
    /// under `Merge::Auto`, falling back to `chunk_ranges` for explicit merge modes.
    fn encode_cjk(&self, text: &str, s: &mut Scratch, mode: Merge) {
        let bytes = text.as_bytes();
        if mode == Merge::Auto && self.singleton_eow.is_none() {
            self.encode_cjk_range(bytes, 0, bytes.len(), s);
            return;
        }
        let mut cur = std::mem::take(&mut s.cjk_cur);
        let mut nxt = std::mem::take(&mut s.cjk_nxt);
        cjk::chunk_ranges(text, &mut cur, &mut nxt);
        for &(ps, pe) in &cur {
            self.emit(&bytes[ps..pe], s, mode);
        }
        s.cjk_cur = cur;
        s.cjk_nxt = nxt;
    }

    /// BPE one ByteLevel chunk while tracking each token's byte span in the input.
    #[allow(clippy::too_many_arguments)]
    fn emit_chunk_offsets(
        &self,
        bytes: &[u8],
        cs: usize,
        ce: usize,
        ids: &mut Vec<u32>,
        spans: &mut Vec<(usize, usize)>,
        toks: &mut Vec<u32>,
        sp: &mut Vec<(usize, usize)>,
        pairs: &mut Vec<(u32, u32)>,
    ) {
        let chunk = &bytes[cs..ce];
        if chunk.is_empty() {
            return;
        }
        if self.ignore_merges {
            if !self.byte_fallback
                && self.singleton_eow.is_none()
                && chunk.len() <= chunk_table::MAX_KEY
            {
                let (lo, hi) = chunk_table::pack(chunk);
                if let Some(id) = self.chunk_table.get(lo, hi) {
                    ids.push(id);
                    spans.push((cs, ce));
                    return;
                }
            } else if let Some(map) = &self.ignore_lookup {
                if let Some(&id) = map.get(chunk) {
                    ids.push(id);
                    spans.push((cs, ce));
                    return;
                }
            }
        }
        toks.clear();
        sp.clear();
        for (j, &b) in chunk.iter().enumerate() {
            let t = self.singleton[b as usize];
            if t >= 0 {
                toks.push(t as u32);
                sp.push((cs + j, cs + j + 1));
            }
        }
        bpe::merge_with_spans(toks, sp, &self.map, pairs);
        ids.extend_from_slice(toks);
        spans.extend_from_slice(sp);
    }

    fn encode_one(&self, text: &str, mode: Merge) -> Vec<u32> {
        self.encode_one_p(text, mode, true)
    }

    /// `prepend`: apply the SentencePiece metaspace prepend (true) or skip it
    /// (false, for non-first fragments under `prepend_scheme="first"`). Only the
    /// metaspace path uses it; all other paths ignore it.
    fn encode_one_p(&self, text: &str, mode: Merge, prepend: bool) -> Vec<u32> {
        // Long single documents: split at proven chunk boundaries and encode the
        // segments in parallel (nests fine inside a rayon batch — work stealing).
        // (That always adds the prefix.)
        if mode == Merge::Auto && text.len() >= SPLIT_MIN && self.splittable() && (prepend || self.sp_fast_meta == SpFastMeta::None) {
            return self.encode_split(text);
        }
        SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut s) => {
                s.dyn_cache.claim(self.uid);
                s.long_cache.claim(self.uid);
                let need = text.len() / 3 + 8;
                if s.out.capacity() < need {
                    s.out = Vec::with_capacity(need);
                } else {
                    s.out.clear();
                }
                self.encode_into(text, mode, prepend, &mut s);
                std::mem::take(&mut s.out)
            }
            // re-entrant use on this thread (not expected): fall back to fresh scratch
            Err(_) => {
                let mut s = Scratch::default();
                self.encode_into(text, mode, prepend, &mut s);
                s.out
            }
        })
    }

    fn encode_into(&self, text: &str, mode: Merge, prepend: bool, s: &mut Scratch) {
        if mode == Merge::Auto && self.sp_fast_meta != SpFastMeta::None && self.encode_sp_fast(text, prepend, true, s) {
            return;
        }
        // The normalizer runs first in the HF pipeline (normalizer -> pre_tokenizer
        // -> model), for ByteLevel models too — not just SentencePiece. Skipping it
        // silently mistokenizes decomposed/combining Unicode (NFD text, jamo, Å, …)
        // on every model that declares one (a large share of popular models).
        let norm = self.normalize(text);
        self.encode_into_norm(norm.as_ref(), mode, prepend, s);
    }

    /// Pipelined 256-deep L1-prefetched `SharedTable`+`SharedLongTable` encoder
    /// for any `slice_only` `PretokPipe` model (e.g. Falcon3, Falcon-H1). Streams
    /// L1-hot windows of byte spans through `pack_wide` + `prefetch` + `flush_recs_spans`.
    fn encode_pipe_piped(&self, text: &str, pipe: &pretok_pipe::PretokPipe, s: &mut Scratch) {
        const CAP: usize = 256;
        let bytes = text.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return;
        }
        let bp = bytes.as_ptr();
        let mut ps = std::mem::take(&mut s.pipe);
        let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); CAP];
        let mut spans_buf = [(0usize, 0usize); CAP];
        let mut cnt = 0usize;
        let mut view = self.learned.view();
        pipe.for_each_slice_spans(text, &mut ps, |spans| {
            for &(a, e) in spans {
                if cnt == 0 {
                    view = self.learned.view();
                }
                let len = e - a;
                let v = if len.wrapping_sub(1) < chunk_table::MAX_KEY {
                    let (lo, hi) = if a + 16 <= n {
                        unsafe { chunk_table::pack_wide(bp.add(a), len) }
                    } else {
                        chunk_table::pack(&bytes[a..e])
                    };
                    let p = view.slot_addr(chunk_table::hash(lo, hi));
                    chunk_table::prefetch(p as *const u8);
                    PipeRec { lo, hi, p }
                } else {
                    PipeRec { lo: 0, hi: 0, p: 0 }
                };
                buf[cnt].write(v);
                spans_buf[cnt] = (a, e);
                cnt += 1;
                if cnt == CAP {
                    // SAFETY: buf[..CAP] initialized.
                    let sl = unsafe { &*(&buf[..CAP] as *const _ as *const [PipeRec]) };
                    self.flush_recs_spans(bytes, n, sl, &spans_buf[..CAP], s, view);
                    cnt = 0;
                }
            }
        });
        if cnt > 0 {
            let sl = unsafe { &*(&buf[..cnt] as *const _ as *const [PipeRec]) };
            self.flush_recs_spans(bytes, n, sl, &spans_buf[..cnt], s, view);
        }
        s.pipe = ps;
    }

    /// `encode_into` for text that is ALREADY normalized. Appends to `s.out`.
    fn encode_into_norm(&self, text: &str, mode: Merge, prepend: bool, s: &mut Scratch) {
        match self.fast_pretok {
            FastPretok::BlockScan => {
                self.encode_bytes(text.as_bytes(), s, mode);
            }
            FastPretok::Cjk => {
                self.encode_cjk(text, s, mode);
            }
            FastPretok::Pipe => {
                let pipe = self.pretok_pipe.as_ref().expect("Pipe mode has pretok_pipe");
                let use_shared =
                    mode == Merge::Auto && !self.byte_fallback && self.singleton_eow.is_none();
                let split_ms = self.safe_meta_split;
                if use_shared && split_ms.is_none() && pipe.is_slice_only() {
                    self.encode_pipe_piped(text, pipe, s);
                    return;
                }
                let mut ps = std::mem::take(&mut s.pipe);
                pipe.for_each_chunk(text, prepend, &self.c2b, &mut ps, |chunk| {
                    if let Some(rep) = split_ms {
                        if let Ok(cs) = std::str::from_utf8(chunk) {
                            self.encode_meta_char(cs, rep, s, mode);
                            return;
                        }
                    }
                    if use_shared {
                        self.emit_chunk(chunk, 0, chunk.len(), chunk.len(), s);
                    } else {
                        self.emit(chunk, s, mode);
                    }
                });
                s.pipe = ps;
            }
            FastPretok::WholeText => {
                if let Some(rep) = self.safe_meta_split {
                    self.encode_meta_char(text, rep, s, mode);
                } else {
                    self.emit(text.as_bytes(), s, mode);
                }
            }
        }
    }

    /// BPE one inter-special fragment directly into `s.out` (zero extra `Vec`
    /// allocation or `SCRATCH` re-borrow). `at_start` => the fragment begins at
    /// byte 0 (gets the metaspace prefix under scheme "first").
    #[inline]
    fn encode_fragment_into(&self, frag: &str, at_start: bool, s: &mut Scratch) {
        if frag.is_empty() {
            return;
        }
        let prepend = self.prepend_scheme != 2 || at_start;
        if frag.len() >= SPLIT_MIN && self.splittable() && (at_start || self.sp_fast_meta == SpFastMeta::None) {
            s.out.extend_from_slice(&self.encode_split(frag));
        } else {
            self.encode_into(frag, Merge::Auto, prepend, s);
        }
    }

    /// Special-token-aware encode of one string appended directly into `s.out`.
    #[inline]
    fn encode_special_into(&self, text: &str, s: &mut Scratch) {
        let Some(ac) = &self.special_ac else {
            self.encode_fragment_into(text, true, s);
            return;
        };
        let Some(first) = self.special_prefilter.find_first(text.as_bytes()) else {
            self.encode_fragment_into(text, true, s);
            return;
        };
        let last = self.each_special(ac, text, first, |part, id| {
            self.encode_fragment_into(&text[part.clone()], part.start == 0, s);
            s.out.push(id);
        });
        self.encode_fragment_into(&text[last..], last == 0, s);
    }

    /// `f(part, id)` for each special token of `text` with the (often empty)
    /// part of the text between it and the one before. The first one is not
    /// before `first`. Returns where the rest of the text begins.
    #[inline]
    fn each_special(&self, ac: &aho_corasick::AhoCorasick, text: &str, first: usize, mut f: impl FnMut(std::ops::Range<usize>, u32)) -> usize {
        debug_assert!(text.is_char_boundary(first));
        let mut last = 0usize;
        for m in ac.find_iter(&text[first..]) {
            let (mut start, mut end) = (first + m.start(), first + m.end());
            if start < last {
                continue;
            }
            let pat = m.pattern().as_usize();
            if self.special_lstrip[pat] {
                start = last + text[last..start].trim_end().len();
            }
            if self.special_rstrip[pat] {
                end = text.len() - text[end..].trim_start().len();
            }
            f(last..start, self.special_ids[pat]);
            last = end;
        }
        last
    }

    /// Is a text of `len` bytes, the only one of a call, worth several threads?
    fn split_one(&self, len: usize) -> bool {
        len >= SPLIT_MIN && self.splittable() && parallel_ok() && rayon::current_num_threads() > 1
    }

    /// Encode a long text (see [`Self::split_one`]) on several threads, with
    /// its special tokens if `special`: the ids if `want_output`, and how many
    /// there are. `None` if the parts of the text depend on each other.
    fn encode_shared(&self, text: &str, special: bool, want_output: bool) -> Option<(Vec<u32>, usize)> {
        let (mut parts, mut after, mut last) = (Vec::new(), Vec::new(), 0);
        if let Some(ac) = self.special_ac.as_ref().filter(|_| special) {
            if let Some(first) = self.special_prefilter.find_first(text.as_bytes()) {
                if self.sp_fast_meta != SpFastMeta::None || !matches!(self.fast_pretok, FastPretok::BlockScan | FastPretok::Cjk) {
                    return None;
                }
                last = self.each_special(ac, text, first, |part, id| {
                    parts.push(Src::Str(&text[part]));
                    after.push(id);
                });
            }
        }
        parts.push(Src::Str(&text[last..]));
        let (ids, counts) = self.encode_src_after::<u32>(&parts, &after, 0, want_output).expect("a str is valid UTF-8");
        Some((ids, after.len() + counts.iter().sum::<usize>()))
    }

    /// The ids of a text that is the only one of a call.
    fn encode_alone(&self, text: &str, special: bool) -> Vec<u32> {
        if self.split_one(text.len()) {
            if let Some((ids, _)) = self.encode_shared(text, special, true) {
                return ids;
            }
        }
        self.with_scratch(|s| {
            let need = text.len() / 3 + 8;
            if s.out.capacity() < need {
                s.out = Vec::with_capacity(need);
            } else {
                s.out.clear();
            }
            if special {
                self.encode_special_into(text, s);
            } else {
                self.encode_into(text, Merge::Auto, true, s);
            }
            std::mem::take(&mut s.out)
        })
    }

    /// Try to encode the EXACT first `min(full_len, max_tokens)` ordinary tokens
    /// of `bytes` in O(`max_tokens`) time without touching the rest of the input.
    ///
    /// Returns `Some(consumed_byte_end)` iff `s.out[start_out..]` is mathematically
    /// proven 100% identical to `full_ordinary_encode(bytes)[..emitted]` and either
    /// `consumed_byte_end == bytes.len()` or `emitted >= max_tokens`. On any edge
    /// case that cannot be proven locally (e.g. non-ASCII inside the prefix of an
    /// NFC model, or a literal `'▁'` inside the prefix of a SentencePiece model),
    /// restores `s.out` and returns `None` so the caller falls back to full encode.
    fn encode_ordinary_prefix_try(
        &self,
        bytes: &[u8],
        max_tokens: usize,
        prepend: bool,
        is_doc_start: bool,
        s: &mut Scratch,
    ) -> Option<usize> {
        let n = bytes.len();
        if n == 0 || max_tokens == 0 {
            return Some(0);
        }
        if n > u32::MAX as usize {
            return None;
        }
        let start_out = s.out.len();

        // 1. SentencePiece fast path (`SpFastMeta`, e.g. Mistral, Gemma-2/3, Phi-3.5, Yi-1.5).
        if self.sp_fast_meta != SpFastMeta::None {
            let need_prepend = match self.sp_fast_meta {
                SpFastMeta::NormPrependAlways => is_doc_start,
                SpFastMeta::NormNoPrepend => false,
                SpFastMeta::Metaspace { prepend_scheme } => {
                    let allow = match prepend_scheme {
                        1 => is_doc_start,
                        2 => is_doc_start && prepend,
                        _ => false,
                    };
                    allow && bytes[0] != b' '
                }
                SpFastMeta::None => unreachable!(),
            };
            let cross = &self.sp_cross_prev;
            let has_cross = self.sp_has_cross;
            let is_safe_split = |p: usize| -> bool {
                if p == 0 || p >= n || bytes[p] != b' ' {
                    return false;
                }
                let prev = bytes[p - 1];
                prev < 0x80 && prev != b' ' && ((cross[(prev as usize) >> 6] >> (prev & 63)) & 1) == 0
            };

            let e0 = Self::next_sp_end(bytes, 0, cross, has_cross);
            if bytes[..e0].contains(&0xE2) && memchr::memmem::find(&bytes[..e0], "\u{2581}".as_bytes()).is_some() {
                return None;
            }
            if need_prepend {
                if e0 < 63 {
                    let mut stack = [0u8; 64];
                    stack[0] = b' ';
                    stack[1..1 + e0].copy_from_slice(&bytes[..e0]);
                    self.emit_sp_chunk_slice(&stack[..1 + e0], s);
                } else {
                    let mut v = Vec::with_capacity(1 + e0);
                    v.push(b' ');
                    v.extend_from_slice(&bytes[..e0]);
                    self.emit_sp_chunk_slice(&v, s);
                }
            } else {
                self.emit_sp_chunk_slice(&bytes[..e0], s);
            }
            let mut pos = e0;
            // Continue until we have >= max_tokens AND sit at a proven-safe boundary
            // (so any literal `'▁'` later in the document cannot walk back past `pos`).
            const PCAP: usize = 64;
            let mut ends = [0u32; PCAP];
            let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); PCAP + X86_PF_DIST];
            while pos < n && (s.out.len() - start_out < max_tokens || !is_safe_split(pos)) {
                let first_a = pos;
                let mut k = 0usize;
                let want_chunks = if s.out.len() - start_out < max_tokens {
                    (max_tokens - (s.out.len() - start_out)).clamp(8, PCAP)
                } else {
                    1
                };
                while pos < n && k < want_chunks {
                    let next = Self::next_sp_end(bytes, pos + 1, cross, has_cross);
                    ends[k] = next as u32;
                    k += 1;
                    pos = next;
                }
                if bytes[first_a..pos].contains(&0xE2)
                    && memchr::memmem::find(&bytes[first_a..pos], "\u{2581}".as_bytes()).is_some()
                {
                    s.out.truncate(start_out);
                    return None;
                }
                if k >= 16 {
                    let view = self.learned.view();
                    let lview = self.long_table.view();
                    Self::fill_recs(bytes, &ends, 0, k, first_a, buf.as_mut_ptr(), view, lview);
                    Self::prime_pipe_prefetch(&mut buf, k);
                    self.flush_recs_sp(bytes, buf.as_ptr() as *const PipeRec, k, &ends[..k], first_a, s, view, lview);
                } else {
                    let mut a = first_a;
                    for &e in &ends[..k] {
                        let eu = e as usize;
                        self.emit_sp_chunk_slice(&bytes[a..eu], s);
                        a = eu;
                    }
                }
            }
            return Some(pos);
        }

        // 2. ByteLevel `BlockScan` (GPT-2, cl100k, o200k, Llama-3/4, Qwen2.5/3, SmolLM3, gpt-oss, ...).
        if self.items_pipe_ok() && (self.normalizer.is_identity() || self.normalizer.is_ascii_identity()) {
            const PCAP: usize = 64;
            let mut ends = [0u32; PCAP + blockscan::SCAN_SLACK];
            let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); PCAP + blockscan::SCAN_SLACK + X86_PF_DIST];
            // For Unicode normalizers (NFC/NFD/NFKC/NFKD, e.g. Qwen2.5/3/3.6, MiniMax),
            // check if a small prefix is non-ASCII up front to avoid scanning twice.
            // Any ASCII byte `< 0x80` is a starter (ccc=0) that never composes backward,
            // so `Norm(bytes[..n]) == Norm(bytes[..cut]) + Norm(bytes[cut..])` exactly.
            let pre_est = max_tokens.saturating_mul(6).saturating_add(256).min(n);
            if !self.normalizer.is_identity()
                && self.normalizer.is_unicode_only()
                && !bytes[..pre_est].is_ascii()
            {
                let mut cut = pre_est;
                let search_lim = pre_est.saturating_add(4096).min(n);
                while cut < search_lim && bytes[cut] >= 0x80 {
                    cut += 1;
                }
                if cut < n && bytes[cut] >= 0x80 {
                    return None;
                }
                let prefix_str = std::str::from_utf8(&bytes[..cut]).ok()?;
                let norm = self.normalizer.apply(prefix_str);
                let nb = norm.as_bytes();
                let nn = nb.len();
                let mut scan = blockscan::Scan::new(0);
                let mut na = 0usize;
                while na < nn && s.out.len() - start_out < max_tokens {
                    let rem = max_tokens - (s.out.len() - start_out);
                    let lim = rem.clamp(16, PCAP);
                    let k = scan.fill(self.kind, nb, nn, &mut ends, 0, lim);
                    if k == 0 {
                        break;
                    }
                    let view = self.learned.view();
                    let lview = self.long_table.view();
                    let first_a = na;
                    na = Self::fill_recs(nb, &ends, 0, k, na, buf.as_mut_ptr(), view, lview);
                    Self::prime_pipe_prefetch(&mut buf, k);
                    self.flush_recs(nb, nn, buf.as_ptr() as *const PipeRec, k, &ends[..k], first_a, s, view, lview);
                }
                if cut == n {
                    return Some(n);
                }
                if s.out.len() - start_out >= max_tokens {
                    let mut nq = na;
                    while nq < nn && nb[nq].is_ascii_whitespace() {
                        nq += 1;
                    }
                    if nq + 4 <= nn {
                        return Some(cut);
                    }
                }
                s.out.truncate(start_out);
                return None;
            }
            let mut scan = blockscan::Scan::new(0);
            let mut a = 0usize;
            while a < n && s.out.len() - start_out < max_tokens {
                let rem = max_tokens - (s.out.len() - start_out);
                let lim = rem.clamp(16, PCAP);
                let k = scan.fill(self.kind, bytes, n, &mut ends, 0, lim);
                if k == 0 {
                    break;
                }
                let view = self.learned.view();
                let lview = self.long_table.view();
                let first_a = a;
                a = Self::fill_recs(bytes, &ends, 0, k, a, buf.as_mut_ptr(), view, lview);
                Self::prime_pipe_prefetch(&mut buf, k);
                self.flush_recs(bytes, n, buf.as_ptr() as *const PipeRec, k, &ends[..k], first_a, s, view, lview);
            }
            if !self.normalizer.is_identity() {
                // Prove `normalizer(text)` starts identically through `a` + whitespace/contraction
                // lookahead: pure ASCII through 4 bytes past any whitespace run after `a`.
                let mut q = a;
                while q < n && bytes[q].is_ascii_whitespace() {
                    q += 1;
                }
                let guard_end = (q + 4).min(n);
                if !bytes[..guard_end].is_ascii() {
                    s.out.truncate(start_out);
                    return None;
                }
            }
            return Some(a);
        }

        // 3. DeepSeek-V3/R1 CJK streaming scanner (`FastPretok::Cjk`, identity normalizer).
        if self.fast_pretok == FastPretok::Cjk
            && self.normalizer.is_identity()
            && !self.byte_fallback
            && self.singleton_eow.is_none()
        {
            const PCAP: usize = 64;
            let mut ends = [0u32; PCAP + blockscan::SCAN_SLACK];
            let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); PCAP + blockscan::SCAN_SLACK + X86_PF_DIST];
            let mut scan = cjk::CjkScan::new(0);
            let mut a = 0usize;
            while a < n && s.out.len() - start_out < max_tokens {
                let rem = max_tokens - (s.out.len() - start_out);
                let lim = rem.clamp(16, PCAP);
                let k = scan.fill(bytes, n, &mut ends, 0, lim);
                if k == 0 {
                    break;
                }
                let view = self.learned.view();
                let lview = self.long_table.view();
                let first_a = a;
                a = Self::fill_recs(bytes, &ends, 0, k, a, buf.as_mut_ptr(), view, lview);
                Self::prime_pipe_prefetch(&mut buf, k);
                self.flush_recs(bytes, n, buf.as_ptr() as *const PipeRec, k, &ends[..k], first_a, s, view, lview);
            }
            return Some(a);
        }

        None
    }

    /// Encode at most the first `max_tokens` ordinary tokens of `text` into `s.out`,
    /// using O(`max_tokens`) early exit when `text` is much longer than `max_tokens`.
    #[inline]
    fn encode_ordinary_prefix_into(&self, text: &str, max_tokens: usize, s: &mut Scratch) {
        if max_tokens == 0 || text.is_empty() {
            return;
        }
        let start_out = s.out.len();
        if text.len() > max_tokens.saturating_mul(6).saturating_add(128)
            && self.encode_ordinary_prefix_try(text.as_bytes(), max_tokens, true, true, s).is_some()
        {
            if s.out.len() > start_out + max_tokens {
                s.out.truncate(start_out + max_tokens);
            }
            return;
        }
        if text.len() >= SPLIT_MIN && self.splittable() {
            s.out.extend_from_slice(&self.encode_split(text));
        } else {
            self.encode_into(text, Merge::Auto, true, s);
        }
        if s.out.len() > start_out + max_tokens {
            s.out.truncate(start_out + max_tokens);
        }
    }

    /// Exact special-token-aware encode of at most the first `max_tokens` tokens
    /// of `text` into `s.out` in O(`max_tokens`) time (even on 100 MB documents
    /// prefixed with chat special tokens like `<|im_start|>user\n...`).
    fn encode_special_prefix_into(&self, text: &str, max_tokens: usize, s: &mut Scratch) {
        if max_tokens == 0 || text.is_empty() {
            return;
        }
        let start_out = s.out.len();
        if text.len() <= max_tokens.saturating_mul(6).saturating_add(128) {
            self.encode_special_into(text, s);
            if s.out.len() > start_out + max_tokens {
                s.out.truncate(start_out + max_tokens);
            }
            return;
        }
        let Some(ac) = &self.special_ac else {
            self.encode_ordinary_prefix_into(text, max_tokens, s);
            return;
        };
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut last = 0usize;
        while last < n && s.out.len() - start_out < max_tokens {
            let rem = max_tokens - (s.out.len() - start_out);
            let before_gap = s.out.len();
            let at_start = last == 0;
            let prepend = self.prepend_scheme != 2 || at_start;
            if let Some(rel_a) = self.encode_ordinary_prefix_try(&bytes[last..], rem, prepend, true, s) {
                let abs_a = last + rel_a;
                // Advance past any whitespace run after `abs_a`: no special token starting
                // strictly after `abs_q` can `lstrip` across the non-whitespace char at `abs_q`.
                let ws_len = text[abs_a..].len() - text[abs_a..].trim_start().len();
                let abs_q = abs_a + ws_len;
                // `+ 2` so 2-byte prefilters (`Prefix2` / `Prefix1Mask`) see a needle starting at `abs_q`.
                let pf_end = (abs_q + 2).min(n);
                if self.special_prefilter.find_first(&bytes[last..pf_end]).is_none() {
                    if s.out.len() > start_out + max_tokens {
                        s.out.truncate(start_out + max_tokens);
                    }
                    return;
                }
                // Check Aho-Corasick ONLY on the local window `last..win_end` covering
                // any match starting at or before `abs_q` (preserving LeftmostLongest).
                let mut win_end = abs_q.saturating_add(self.special_max_len).saturating_add(1).min(n);
                while win_end < n && !text.is_char_boundary(win_end) {
                    win_end += 1;
                }
                match ac.find(&text[last..win_end]) {
                    None => {
                        if s.out.len() > start_out + max_tokens {
                            s.out.truncate(start_out + max_tokens);
                        }
                        return;
                    }
                    Some(m) if last + m.start() > abs_q => {
                        if s.out.len() > start_out + max_tokens {
                            s.out.truncate(start_out + max_tokens);
                        }
                        return;
                    }
                    Some(m) => {
                        s.out.truncate(before_gap);
                        let pat = m.pattern().as_usize();
                        let mut start = last + m.start();
                        let mut end = last + m.end();
                        if self.special_lstrip[pat] {
                            start = last + text[last..start].trim_end().len();
                        }
                        if self.special_rstrip[pat] {
                            end = n - text[end..].trim_start().len();
                        }
                        if start > last {
                            self.encode_fragment_into(&text[last..start], at_start, s);
                        }
                        if s.out.len() - start_out >= max_tokens {
                            s.out.truncate(start_out + max_tokens);
                            return;
                        }
                        s.out.push(self.special_ids[pat]);
                        last = end;
                        continue;
                    }
                }
            }
            // Fallback for the remaining tail when `encode_ordinary_prefix_try` declined
            // (e.g. non-ASCII inside NFC prefix, literal `'▁'` in SP prefix, or Pipe model).
            if last == 0 {
                self.encode_special_into(text, s);
            } else {
                for m in ac.find_iter(&text[last..]) {
                    let ms = last + m.start();
                    let me = last + m.end();
                    if ms < last {
                        continue;
                    }
                    let pat = m.pattern().as_usize();
                    let (mut start, mut end) = (ms, me);
                    if self.special_lstrip[pat] {
                        start = last + text[last..start].trim_end().len();
                    }
                    if self.special_rstrip[pat] {
                        end = n - text[end..].trim_start().len();
                    }
                    if start > last {
                        self.encode_fragment_into(&text[last..start], false, s);
                    }
                    if s.out.len() - start_out >= max_tokens {
                        break;
                    }
                    s.out.push(self.special_ids[pat]);
                    last = end;
                    if s.out.len() - start_out >= max_tokens {
                        break;
                    }
                }
                if last < n && s.out.len() - start_out < max_tokens {
                    self.encode_fragment_into(&text[last..], false, s);
                }
            }
            break;
        }
        if s.out.len() > start_out + max_tokens {
            s.out.truncate(start_out + max_tokens);
        }
    }

    /// Search backward in `lo..=hint` (`0 < p < b.len()`) for the rightmost byte
    /// offset `p` proven to be an exact ordinary chunk & normalizer boundary:
    /// `encode(text) == encode(text[..p]) || encode_nonfirst(text[p..])`.
    fn find_safe_ordinary_split_before(&self, b: &[u8], hint: usize, lo: usize) -> Option<usize> {
        let n = b.len();
        if n < 4 || hint == 0 || lo >= hint || hint >= n {
            return None;
        }
        // 1. SentencePiece (`SpFastMeta`, e.g. Gemma-2/3, Mistral, Phi-3.5, Yi-1.5).
        if self.sp_fast_meta != SpFastMeta::None {
            let cross = &self.sp_cross_prev;
            let mut hi = hint + 1;
            let min_p = lo.max(1);
            while hi > min_p {
                let rel = memchr::memrchr(b' ', &b[min_p..hi])?;
                let p = min_p + rel;
                let prev = b[p - 1];
                if prev < 0x80 && prev != b' ' && ((cross[(prev as usize) >> 6] >> (prev & 63)) & 1) == 0 {
                    return Some(p);
                }
                hi = p;
            }
            return None;
        }
        if self.singleton_eow.is_some()
            || !(self.normalizer.is_identity() || self.normalizer.is_unicode_only())
        {
            return None;
        }
        let id_norm = self.normalizer.is_identity();
        // 2. DeepSeek-V3/R1 CJK (`\n` + alphanumeric or CJK lead byte).
        if self.fast_pretok == FastPretok::Cjk {
            let mut hi = hint;
            let min_nl = lo.saturating_sub(1);
            while hi > min_nl {
                let rel = memchr::memrchr(b'\n', &b[min_nl..hi])?;
                let nl = min_nl + rel;
                let p = nl + 1;
                if p < n {
                    let c = b[p];
                    let ok = if id_norm {
                        c.is_ascii_alphanumeric() || (0xE4..=0xE9).contains(&c)
                    } else {
                        c.is_ascii_alphabetic() && (p + 1 == n || b[p + 1] < 0x80)
                    };
                    if ok {
                        return Some(p);
                    }
                }
                hi = nl;
            }
            return None;
        }
        // 3. ByteLevel `BlockScan` (GPT-2, cl100k, o200k, Qwen2.5/3/3.6, Llama-3/4,
        //    gpt-oss, SmolLM3, Seed-Coder):
        //    First try exact single-space boundary `[a-z] [A-Za-z]` (works even on
        //    10 MB single-line docs with ZERO newlines!), then fall back to `\n[A-Za-z]`.
        if self.fast_pretok == FastPretok::BlockScan {
            let mut hi = (hint + 1).min(n - 1);
            let min_p = lo.max(1);
            while hi > min_p {
                let Some(rel) = memchr::memrchr(b' ', &b[min_p..hi]) else {
                    break;
                };
                let p = min_p + rel;
                if b[p - 1].is_ascii_lowercase()
                    && b[p + 1].is_ascii_alphabetic()
                    && (id_norm || p + 2 == n || b[p + 2] < 0x80)
                {
                    return Some(p);
                }
                hi = p;
            }
            let mut hi = hint;
            let min_nl = lo.saturating_sub(1);
            while hi > min_nl {
                let rel = memchr::memrchr(b'\n', &b[min_nl..hi])?;
                let nl = min_nl + rel;
                let p = nl + 1;
                if p < n && b[p].is_ascii_alphabetic() && (id_norm || p + 1 == n || b[p + 1] < 0x80) {
                    return Some(p);
                }
                hi = nl;
            }
            return None;
        }
        // 4. Slice-only `Pipe` (`Falcon-H1`, `Falcon3`) when splittable (`\n[A-Za-z]`).
        if self.fast_pretok == FastPretok::Pipe && self.splittable() {
            let mut hi = hint;
            let min_nl = lo.saturating_sub(1);
            while hi > min_nl {
                let rel = memchr::memrchr(b'\n', &b[min_nl..hi])?;
                let nl = min_nl + rel;
                let p = nl + 1;
                if p < n && b[p].is_ascii_alphabetic() && (id_norm || p + 1 == n || b[p + 1] < 0x80) {
                    return Some(p);
                }
                hi = nl;
            }
        }
        None
    }

    /// Encode a proven non-first interior suffix fragment `sub` (starting at `p > 0`
    /// inside an ordinary text span) into `s.out`.
    #[inline]
    fn encode_ordinary_nonfirst_into(&self, sub: &str, s: &mut Scratch) {
        if sub.is_empty() {
            return;
        }
        if self.sp_fast_meta != SpFastMeta::None {
            let ok = self.encode_sp_fast(sub, false, false, s);
            debug_assert!(ok);
            return;
        }
        self.encode_into(sub, Merge::Auto, false, s);
    }

    /// Encode at most the LAST `max_tokens` ordinary tokens of `text` into `s.out`,
    /// using O(`max_tokens`) backward-window suffix splitting when `text` is much
    /// longer than `max_tokens`.
    fn encode_ordinary_suffix_into(&self, text: &str, max_tokens: usize, s: &mut Scratch) {
        if max_tokens == 0 || text.is_empty() {
            return;
        }
        let start_out = s.out.len();
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut win = max_tokens.saturating_mul(8).saturating_add(512);
        for _ in 0..2 {
            if n <= win.saturating_add(256) {
                break;
            }
            let hint = n - win;
            let lo = hint.saturating_sub(4096).max(1);
            if let Some(p) = self.find_safe_ordinary_split_before(bytes, hint, lo) {
                self.encode_ordinary_nonfirst_into(&text[p..], s);
                let got = s.out.len() - start_out;
                if got >= max_tokens {
                    if got > max_tokens {
                        s.out.drain(start_out..s.out.len() - max_tokens);
                    }
                    return;
                }
                s.out.truncate(start_out);
            }
            win = win.saturating_mul(4);
        }
        if n >= SPLIT_MIN && self.splittable() {
            s.out.extend_from_slice(&self.encode_split(text));
        } else {
            self.encode_into(text, Merge::Auto, true, s);
        }
        let got = s.out.len() - start_out;
        if got > max_tokens {
            s.out.drain(start_out..s.out.len() - max_tokens);
        }
    }

    /// Exact special-token-aware encode of at most the LAST `max_tokens` tokens of
    /// `text` into `s.out` in O(`max_tokens`) time (even on 100 MB chat logs!).
    fn encode_special_suffix_into(&self, text: &str, max_tokens: usize, s: &mut Scratch) {
        if max_tokens == 0 || text.is_empty() {
            return;
        }
        let Some(ac) = &self.special_ac else {
            self.encode_ordinary_suffix_into(text, max_tokens, s);
            return;
        };
        let start_out = s.out.len();
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut win = max_tokens.saturating_mul(8).saturating_add(512);
        for _ in 0..2 {
            if n <= win.saturating_add(256) {
                break;
            }
            let mut hint = n - win;
            let min_lo = hint.saturating_sub(8192).max(1);
            let mut found_p = None;
            // Try up to 4 candidate ordinary split points, verifying none lies inside
            // or adjacent to any special token (including lstrip/rstrip whitespace reach).
            for _ in 0..4 {
                if hint <= min_lo {
                    break;
                }
                let Some(p) = self.find_safe_ordinary_split_before(bytes, hint, min_lo) else {
                    break;
                };
                let ws_lo = text[..p].trim_end().len();
                let ws_after = text[p..].len() - text[p..].trim_start().len();
                if ws_lo > 0 && p + ws_after < n {
                    let mut guard_lo = ws_lo.saturating_sub(self.special_max_len + 2);
                    while guard_lo > 0 && !text.is_char_boundary(guard_lo) {
                        guard_lo -= 1;
                    }
                    let mut guard_hi = (p + ws_after + self.special_max_len + 2).min(n);
                    while guard_hi < n && !text.is_char_boundary(guard_hi) {
                        guard_hi += 1;
                    }
                    let clear = if self.special_prefilter.find_first(&bytes[guard_lo..guard_hi]).is_none() {
                        true
                    } else {
                        // Scan every special-token match starting in `guard_lo..=p+ws_after`
                        // using standard unanchored LeftmostLongest `ac.find` (zero StartKind::Both
                        // build overhead): LeftmostLongest skips non-matching spans in one jump and
                        // returns the longest match at `ms`, mathematically ruling out ANY special
                        // token crossing or reaching `p` (including via lstrip/rstrip) even when
                        // unrelated specials like `\n` appear nearby in Gemma-3.
                        let scan_hi = (p + ws_after + 1).min(n);
                        let mut ok = true;
                        let mut s_idx = guard_lo;
                        while s_idx < scan_hi {
                            let Some(m) = ac.find(&text[s_idx..guard_hi]) else {
                                break;
                            };
                            let ms = s_idx + m.start();
                            if ms >= scan_hi {
                                break;
                            }
                            let me = s_idx + m.end();
                            let pat = m.pattern().as_usize();
                            let start = if self.special_lstrip[pat] {
                                text[..ms].trim_end().len()
                            } else {
                                ms
                            };
                            let end = if self.special_rstrip[pat] {
                                n - text[me..].trim_start().len()
                            } else {
                                me
                            };
                            if start <= p && end >= p {
                                ok = false;
                                break;
                            }
                            // Advance past `ms` to the next UTF-8 char boundary so any overlapping
                            // special starting after `ms` is still checked.
                            s_idx = ms + text[ms..].chars().next().map_or(1, char::len_utf8);
                        }
                        ok
                    };
                    if clear {
                        found_p = Some(p);
                        break;
                    }
                    hint = guard_lo;
                } else {
                    hint = p.saturating_sub(1);
                }
            }
            if let Some(p) = found_p {
                let sub = &text[p..];
                let sb = sub.as_bytes();
                let sn = sb.len();
                if let Some(first) = self.special_prefilter.find_first(sb) {
                    let mut last = 0usize;
                    let mut first_frag = true;
                    for m in ac.find_iter(&sub[first..]) {
                        let ms = first + m.start();
                        let me = first + m.end();
                        if ms < last {
                            continue;
                        }
                        let pat = m.pattern().as_usize();
                        let (mut start, mut end) = (ms, me);
                        if self.special_lstrip[pat] {
                            start = last + sub[last..start].trim_end().len();
                        }
                        if self.special_rstrip[pat] {
                            end = sn - sub[end..].trim_start().len();
                        }
                        if start > last {
                            if first_frag {
                                self.encode_ordinary_nonfirst_into(&sub[last..start], s);
                            } else {
                                self.encode_fragment_into(&sub[last..start], false, s);
                            }
                        }
                        s.out.push(self.special_ids[pat]);
                        first_frag = false;
                        last = end;
                    }
                    if last < sn {
                        if first_frag {
                            self.encode_ordinary_nonfirst_into(&sub[last..], s);
                        } else {
                            self.encode_fragment_into(&sub[last..], false, s);
                        }
                    }
                } else {
                    self.encode_ordinary_nonfirst_into(sub, s);
                }
                let got = s.out.len() - start_out;
                if got >= max_tokens {
                    if got > max_tokens {
                        s.out.drain(start_out..s.out.len() - max_tokens);
                    }
                    return;
                }
                s.out.truncate(start_out);
            }
            win = win.saturating_mul(4);
        }
        self.encode_special_into(text, s);
        let got = s.out.len() - start_out;
        if got > max_tokens {
            s.out.drain(start_out..s.out.len() - max_tokens);
        }
    }

    /// Encode a batch of text views serially into ONE flat `Vec<u32>` + row ends
    /// (single `SCRATCH` borrow, zero per-row `Vec` allocations, zero rayon wakeup).
    /// When `trunc_cap` is `Some((cap, left))`, uses O(`cap`) early-exit prefix
    /// (`left == false`) or suffix (`left == true`) encoding.
    fn encode_special_serial_flat_cap(
        &self,
        views: &[&str],
        total_bytes: usize,
        trunc_cap: Option<(usize, bool)>,
    ) -> (Vec<u32>, Vec<usize>) {
        let est = match trunc_cap {
            Some((cap, _)) => views.len().saturating_mul(cap.min(4096)).min(total_bytes / 3 + views.len() * 2) + 8,
            None => total_bytes / 3 + views.len() * 2 + 8,
        };
        let run = |s: &mut Scratch| -> (Vec<u32>, Vec<usize>) {
            let saved = std::mem::take(&mut s.out);
            s.out = Vec::with_capacity(est);
            let mut ends = Vec::with_capacity(views.len());
            match trunc_cap {
                Some((cap, false)) => {
                    for &t in views {
                        self.encode_special_prefix_into(t, cap, s);
                        ends.push(s.out.len());
                    }
                }
                Some((cap, true)) => {
                    for &t in views {
                        self.encode_special_suffix_into(t, cap, s);
                        ends.push(s.out.len());
                    }
                }
                None => {
                    for &t in views {
                        self.encode_special_into(t, s);
                        ends.push(s.out.len());
                    }
                }
            }
            let flat = std::mem::replace(&mut s.out, saved);
            (flat, ends)
        };
        SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut s) => {
                s.dyn_cache.claim(self.uid);
                s.long_cache.claim(self.uid);
                run(&mut s)
            }
            Err(_) => {
                let mut s = Scratch::default();
                run(&mut s)
            }
        })
    }

    /// Encode a batch of text views in parallel into a small number of flat
    /// per-chunk `(Vec<u32>, Vec<usize>)` buffers (avoiding N per-row heap allocs).
    fn encode_special_par_chunks_cap(
        &self,
        views: &[&str],
        num_threads: usize,
        trunc_cap: Option<(usize, bool)>,
    ) -> Vec<(Vec<u32>, Vec<usize>)> {
        let n = views.len();
        let target_chunks = if num_threads == 0 {
            rayon::current_num_threads().saturating_mul(2)
        } else {
            num_threads.min(1024).saturating_mul(2)
        }
        .max(1);
        let chunk_len = n.div_ceil(target_chunks).max(16);
        let run = || {
            views
                .par_chunks(chunk_len)
                .map(|slice| {
                    let bytes: usize = slice.iter().map(|t| t.len()).sum();
                    self.encode_special_serial_flat_cap(slice, bytes, trunc_cap)
                })
                .collect::<Vec<_>>()
        };
        if num_threads == 0 {
            run()
        } else {
            match fixed_pool(num_threads.min(1024)) {
                Some(pool) => pool.install(run),
                None => run(),
            }
        }
    }

    /// Build byte-balanced `(lo, hi)` task spans over `FastItem`s so uniform
    /// short-prompt batches, small batches of large docs, and skewed chat batches
    /// all scale cleanly across cores with one `SCRATCH` borrow per task.
    fn fast_item_tasks(items: &[FastItem], eff_work: usize, lim: usize, nt: usize) -> Vec<(usize, usize)> {
        let n = items.len();
        let unit = (eff_work / (nt * 4)).clamp(4096, 1 << 20);
        let mut tasks = Vec::with_capacity((eff_work / unit).min(n) + 4);
        let (mut st, mut acc) = (0usize, 0usize);
        for (i, it) in items.iter().enumerate() {
            acc += it.work(lim).max(1);
            if acc >= unit {
                tasks.push((st, i + 1));
                st = i + 1;
                acc = 0;
            }
        }
        if st < n {
            tasks.push((st, n));
        }
        tasks
    }

    /// Whether the tokens of a text up to a [`block_cut`] are the first ones of
    /// the whole text, as `split_points` needs it too: `Some(true)` if only up to
    /// a space between letters, which no normalization joins with a neighbour.
    fn head_rule(&self, special: bool) -> Option<bool> {
        if self.fast_pretok != FastPretok::BlockScan || self.singleton_eow.is_some() || (special && self.special_cut) {
            return None;
        }
        if self.normalizer.is_identity() {
            Some(false)
        } else {
            self.normalizer.is_unicode_only().then_some(true)
        }
    }

    /// The beginning of a long `str` that is not ASCII, if it may be enough for
    /// the first `cap` tokens ([`FastItem::head`]): if it has fewer, it is not.
    fn head_text<'a>(&self, text: pyo3::Borrowed<'a, '_, PyAny>, cap: usize, special: bool) -> Option<Text<'a>> {
        let spaces = self.head_rule(special)?;
        let wide = WideStr::of(text).filter(|w| w.len <= FAST_LEN_MASK)?;
        let tag = match wide.kind {
            1 => FAST_WIDE1,
            2 => FAST_WIDE2,
            _ => FAST_WIDE4,
        };
        let n = FastItem { obj: text.as_ptr(), ptr: wide.data, len_tag: wide.len | tag << FAST_TAG_SHIFT }.head(cap, spaces)?;
        let mut buf = TEXT_BUF.take();
        buf.clear();
        let done = wide.append_utf8(0, n, &mut buf).is_ok();
        let text = Text::Own(buf);
        done.then_some(text)
    }

    /// `one_row` for the text `obj`, of which only the beginning is converted if
    /// that is enough.
    fn one_row_of<'py>(&self, py: Python<'py>, obj: &Bound<'py, PyAny>, frame: RowFrame) -> PyResult<(Bound<'py, PyList>, Option<Bound<'py, PyList>>)> {
        let row = |text: &str| {
            let early = frame.budget.is_some_and(|cap| Self::early_worthy((cap, frame.trunc_left), text.len()));
            self.one_row(py, text, RowFrame { early, ..frame })
        };
        if let Some(cap) = frame.budget.filter(|_| !frame.trunc_left) {
            if let Some(text) = self.head_text(obj.as_borrowed(), cap, true) {
                let res = row(&text);
                if res.0.len() == frame.prefix.len() + cap + frame.suffix.len() {
                    return Ok(res);
                }
            }
        }
        let text: Text = obj.extract()?;
        Ok(row(&text))
    }

    /// Append the tokens of item `idx` to `s.out`: all, or the first or last
    /// `trunc_cap.0` of them.
    fn encode_item_cap(
        &self,
        it: FastItem,
        idx: usize,
        special: bool,
        trunc_cap: Option<(usize, bool)>,
        wide_buf: &mut Vec<u8>,
        s: &mut Scratch,
    ) -> Result<(), BadInput> {
        if let (Some((cap, false)), Some(spaces)) = (trunc_cap, self.head_rule(special)) {
            if let Some(n) = it.head(cap, spaces) {
                let start = s.out.len();
                let t = FastItem { len_tag: it.len_tag & !FAST_LEN_MASK | n, ..it }.as_str(idx, wide_buf)?;
                if special {
                    self.encode_special_prefix_into(t, cap, s);
                } else {
                    self.encode_ordinary_prefix_into(t, cap, s);
                }
                if s.out.len() - start >= cap {
                    return Ok(());
                }
                s.out.truncate(start);
            }
        }
        let t = it.as_str(idx, wide_buf)?;
        if !t.is_empty() {
            match (special, trunc_cap) {
                (true, Some((cap, false))) => self.encode_special_prefix_into(t, cap, s),
                (true, Some((cap, true))) => self.encode_special_suffix_into(t, cap, s),
                (true, None) => self.encode_special_into(t, s),
                (false, Some((cap, false))) => self.encode_ordinary_prefix_into(t, cap, s),
                (false, Some((cap, true))) => self.encode_ordinary_suffix_into(t, cap, s),
                (false, None) => self.encode_into(t, Merge::Auto, true, s),
            }
        }
        Ok(())
    }

    /// About how many bytes of a document are read for its first `cap` tokens,
    /// or its last ones if `left`.
    fn read_limit((cap, left): (usize, bool)) -> usize {
        let (each, more) = if left { (8, 512) } else { (6, 128) };
        cap.saturating_mul(each).saturating_add(more)
    }

    /// `row(i, ids)` with the first or last `trunc_cap.0` tokens of each item,
    /// on several threads.
    fn encode_rows_cap(
        &self,
        items: &[FastItem],
        num_threads: usize,
        special: bool,
        trunc_cap: (usize, bool),
        row: impl Fn(usize, &[u32]) + Sync,
    ) -> Result<(), BadInput> {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let lim = Self::read_limit(trunc_cap);
        let work: usize = items.iter().map(|it| it.work(lim)).sum();
        let nt = Self::threads_for(num_threads);
        let tasks = if nt == 1 || items.len() <= 1 || work < Self::PAR_MIN_WORK || !parallel_ok() {
            vec![(0, items.len())]
        } else {
            Self::fast_item_tasks(items, work, lim, nt)
        };
        let (bad_wide, bad_doc) = (AtomicUsize::new(usize::MAX), AtomicUsize::new(usize::MAX));
        let next = AtomicUsize::new(0);
        Self::on_threads(num_threads, nt, tasks.len(), || {
            self.with_scratch(|s| {
                let saved = std::mem::take(&mut s.out);
                s.out = s.task_out.pop().unwrap_or_default();
                let mut wide_buf = Vec::new();
                while let Some(&(lo, hi)) = tasks.get(next.fetch_add(1, Relaxed)) {
                    for (i, &it) in items.iter().enumerate().take(hi).skip(lo) {
                        s.out.clear();
                        match self.encode_item_cap(it, i, special, Some(trunc_cap), &mut wide_buf, s) {
                            Ok(()) => row(i, &s.out),
                            Err(BadInput::Wide(d)) => _ = bad_wide.fetch_min(d, Relaxed),
                            Err(BadInput::Bytes(d)) => _ = bad_doc.fetch_min(d, Relaxed),
                        }
                    }
                }
                let buf = std::mem::replace(&mut s.out, saved);
                s.keep_task_out(vec![buf]);
            })
        });
        match (bad_wide.into_inner(), bad_doc.into_inner()) {
            (usize::MAX, usize::MAX) => Ok(()),
            (usize::MAX, d) => Err(BadInput::Bytes(d)),
            (d, _) => Err(BadInput::Wide(d)),
        }
    }

    /// Universal zero-`PyText` / zero-`Vec<Vec<u32>>` flat batch encoder over
    /// `FastItem`s for ALL model families (Cjk/DeepSeek, SpFastMeta/Gemma/Mistral,
    /// Pipe/Falcon, NFC/Qwen3.6, and early-exit right/left truncation on any model).
    #[allow(clippy::type_complexity)]
    fn encode_fast_items_flat_cap(
        &self,
        items: &[FastItem],
        work: usize,
        num_threads: usize,
        special: bool,
        trunc_cap: Option<(usize, bool)>,
    ) -> Result<Vec<(Vec<u32>, Vec<usize>)>, BadInput> {
        use std::sync::atomic::{AtomicUsize, Ordering::*};
        let n = items.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let lim = match trunc_cap {
            Some((cap, true)) => cap.saturating_mul(8).saturating_add(512),
            Some((cap, false)) => cap.saturating_mul(6).saturating_add(128),
            None => usize::MAX,
        };
        let eff_work: usize = if trunc_cap.is_some() {
            items.iter().map(|it| it.work(lim)).sum()
        } else {
            work
        };
        let nt = if num_threads == 0 {
            rayon::current_num_threads()
        } else {
            num_threads.min(1024)
        }
        .max(1);
        let bad_wide = AtomicUsize::new(usize::MAX);
        let bad_doc = AtomicUsize::new(usize::MAX);

        let encode_span = |lo: usize, hi: usize| -> (Vec<u32>, Vec<usize>) {
            let span = &items[lo..hi];
            let span_bytes: usize = span.iter().map(|it| it.len().min(lim)).sum();
            let est = match trunc_cap {
                Some((cap, _)) => {
                    span.len().saturating_mul(cap.min(4096)).min(span_bytes / 3 + span.len() * 2) + 8
                }
                None => span_bytes / 3 + span.len() * 2 + 8,
            };
            let run = |s: &mut Scratch| -> (Vec<u32>, Vec<usize>) {
                let saved = std::mem::take(&mut s.out);
                s.out = Vec::with_capacity(est);
                let mut ends = Vec::with_capacity(span.len());
                let mut wide_buf = Vec::new();
                for (off, &it) in span.iter().enumerate() {
                    match self.encode_item_cap(it, lo + off, special, trunc_cap, &mut wide_buf, s) {
                        Ok(()) => {}
                        Err(BadInput::Wide(d)) => _ = bad_wide.fetch_min(d, Relaxed),
                        Err(BadInput::Bytes(d)) => _ = bad_doc.fetch_min(d, Relaxed),
                    }
                    ends.push(s.out.len());
                }
                let flat = std::mem::replace(&mut s.out, saved);
                (flat, ends)
            };
            SCRATCH.with(|cell| match cell.try_borrow_mut() {
                Ok(mut s) => {
                    s.dyn_cache.claim(self.uid);
                    s.long_cache.claim(self.uid);
                    run(&mut s)
                }
                Err(_) => {
                    let mut s = Scratch::default();
                    run(&mut s)
                }
            })
        };

        let chunks = if nt == 1 || n <= 1 || !parallel_ok() || eff_work < Self::PAR_MIN_WORK {
            vec![encode_span(0, n)]
        } else {
            let tasks = Self::fast_item_tasks(items, eff_work, lim, nt);
            if tasks.len() <= 1 {
                vec![encode_span(0, n)]
            } else {
                let mut out: Vec<(Vec<u32>, Vec<usize>)> = Vec::with_capacity(tasks.len());
                let to = Slots(out.as_mut_ptr());
                let next = AtomicUsize::new(0);
                Self::on_threads(num_threads, nt, tasks.len(), || loop {
                    let k = next.fetch_add(1, Relaxed);
                    let Some(&(lo, hi)) = tasks.get(k) else { break };
                    // SAFETY: within the capacity; task `k` is ours
                    unsafe { to.at(k).write(encode_span(lo, hi)) };
                });
                // SAFETY: all tasks are done
                unsafe { out.set_len(tasks.len()) };
                out
            }
        };
        let bw = bad_wide.load(Relaxed);
        if bw != usize::MAX {
            return Err(BadInput::Wide(bw));
        }
        let bd = bad_doc.load(Relaxed);
        if bd != usize::MAX {
            return Err(BadInput::Bytes(bd));
        }
        Ok(chunks)
    }

    /// Universal zero-`PyText` / zero-output-alloc token counter over `FastItem`s
    /// for ALL model families (Cjk, SpFastMeta, Pipe, NFC, etc.).
    fn count_fast_items(
        &self,
        items: &[FastItem],
        work: usize,
        num_threads: usize,
        special: bool,
    ) -> Result<Vec<usize>, BadInput> {
        use std::sync::atomic::{AtomicUsize, Ordering::*};
        let n = items.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut counts = vec![0usize; n];
        let nt = if num_threads == 0 {
            rayon::current_num_threads()
        } else {
            num_threads.min(1024)
        }
        .max(1);
        let bad_wide = AtomicUsize::new(usize::MAX);
        let bad_doc = AtomicUsize::new(usize::MAX);

        let count_span = |lo: usize, dst: &mut [usize]| {
            let span = &items[lo..lo + dst.len()];
            let mut run = |s: &mut Scratch| {
                let mut wide_buf = Vec::new();
                for (off, (&it, out_c)) in span.iter().zip(dst.iter_mut()).enumerate() {
                    let idx = lo + off;
                    let t = match it.as_str(idx, &mut wide_buf) {
                        Ok(t) => t,
                        Err(BadInput::Wide(d)) => {
                            bad_wide.fetch_min(d, Relaxed);
                            continue;
                        }
                        Err(BadInput::Bytes(d)) => {
                            bad_doc.fetch_min(d, Relaxed);
                            continue;
                        }
                    };
                    if t.is_empty() {
                        *out_c = 0;
                    } else {
                        s.out.clear();
                        if special {
                            self.encode_special_into(t, s);
                        } else {
                            self.encode_into(t, Merge::Auto, true, s);
                        }
                        *out_c = s.out.len();
                    }
                }
            };
            SCRATCH.with(|cell| match cell.try_borrow_mut() {
                Ok(mut s) => {
                    s.dyn_cache.claim(self.uid);
                    s.long_cache.claim(self.uid);
                    run(&mut s);
                }
                Err(_) => {
                    let mut s = Scratch::default();
                    run(&mut s);
                }
            });
        };

        if nt == 1 || n <= 1 || !parallel_ok() || work < Self::PAR_MIN_WORK {
            count_span(0, &mut counts);
        } else {
            let tasks = Self::fast_item_tasks(items, work, usize::MAX, nt);
            if tasks.len() <= 1 {
                count_span(0, &mut counts);
            } else {
                struct CpPtr(*mut usize);
                unsafe impl Sync for CpPtr {}
                impl CpPtr {
                    fn get(&self) -> *mut usize { self.0 }
                }
                let cp = CpPtr(counts.as_mut_ptr());
                let run = || {
                    tasks.par_iter().for_each(|&(lo, hi)| {
                        // SAFETY: `tasks` partitions `0..n` into disjoint `[lo..hi)` slices.
                        let dst = unsafe { std::slice::from_raw_parts_mut(cp.get().add(lo), hi - lo) };
                        count_span(lo, dst);
                    });
                };
                if num_threads == 0 {
                    run();
                } else {
                    match fixed_pool(nt) {
                        Some(pool) => pool.install(run),
                        None => run(),
                    }
                }
            }
        }
        let bw = bad_wide.load(Relaxed);
        if bw != usize::MAX {
            return Err(BadInput::Wide(bw));
        }
        let bd = bad_doc.load(Relaxed);
        if bd != usize::MAX {
            return Err(BadInput::Bytes(bd));
        }
        Ok(counts)
    }

    /// Is a text of `len` bytes so long that looking for its first `cap` tokens
    /// (the last ones if `left`) alone pays off?
    fn early_worthy((cap, left): (usize, bool), len: usize) -> bool {
        len > if left { cap.saturating_mul(8).saturating_add(768) } else { cap.saturating_mul(6).saturating_add(128) }
    }

    /// The ids of `text` in `s.out`; with `cap` at least its first (`true`:
    /// last) so many, if it has them.
    fn encode_special_cap(&self, text: &str, cap: Option<(usize, bool)>, s: &mut Scratch) {
        s.out.clear();
        match cap {
            _ if text.is_empty() => {}
            None => self.encode_special_into(text, s),
            Some((b, true)) => self.encode_special_suffix_into(text, b, s),
            Some((b, false)) => self.encode_special_prefix_into(text, b, s),
        }
    }

    /// The lists of [`RowFrame`] for one text.
    fn one_row<'py>(&self, py: Python<'py>, text: &str, frame: RowFrame) -> (Bound<'py, PyList>, Option<Bound<'py, PyList>>) {
        let RowFrame { prefix, suffix, budget, trunc_left, mask, early } = frame;
        let cap = budget.filter(|_| early).map(|b| (b, trunc_left));
        let work = cap.map_or(text.len(), |c| text.len().min(Self::read_limit(c)));
        let encode = |s: &mut Scratch| self.encode_special_cap(text, cap, s);
        let lists = |ids: &[u32]| {
            let keep = budget.map_or(ids.len(), |b| b.min(ids.len()));
            let ids = if trunc_left { &ids[ids.len() - keep..] } else { &ids[..keep] };
            let n = prefix.len() + ids.len() + suffix.len();
            let ints = self.ints(py);
            // SAFETY: every slot of a new list is filled once, with an owned
            // reference; the GIL is held
            unsafe {
                use pyo3::ffi;
                #[cfg(not(any(PyPy, GraalPy)))]
                if let Some(pool) = ints.pool {
                    let row = Self::new_int_list(py, n, |mut to| {
                        for part in [prefix, ids, suffix] {
                            Self::fill_ids(pool, part, to);
                            to = to.add(part.len());
                        }
                    });
                    return (row, mask.then(|| Self::new_int_list(py, n, |to| pool.fill_same(1, to, n))));
                }
                let new = |list: *mut ffi::PyObject| -> Bound<'py, PyList> {
                    assert!(!list.is_null(), "list alloc");
                    untrack_int_list(list);
                    Bound::from_owned_ptr(py, list).cast_into_unchecked()
                };
                let row = new(ffi::PyList_New(n as ffi::Py_ssize_t));
                let mut at = 0;
                for part in [prefix, ids, suffix] {
                    Self::fill_pylist_prefetched(ints, part, row.as_ptr(), at);
                    at += part.len();
                }
                let ones = mask.then(|| {
                    let one = PyList::new(py, [1u32]).expect("list alloc");
                    new(ffi::PySequence_Repeat(one.as_ptr(), n as ffi::Py_ssize_t))
                });
                (row, ones)
            }
        };
        if work < Self::DETACH_MIN {
            return self.with_scratch(|s| {
                encode(s);
                lists(&s.out)
            });
        }
        let ids = py.detach(|| {
            if cap.is_none() && self.split_one(work) {
                if let Some((ids, _)) = self.encode_shared(text, true, true) {
                    return ids;
                }
            }
            self.with_scratch(|s| {
                let need = work / 3 + 8;
                if s.out.capacity() < need {
                    s.out = Vec::with_capacity(need);
                }
                encode(s);
                std::mem::take(&mut s.out)
            })
        });
        let res = lists(&ids);
        // the thread keeps the buffer for the next text
        if ids.capacity() <= 1 << 20 {
            let _ = SCRATCH.try_with(|cell| {
                if let Ok(mut s) = cell.try_borrow_mut() {
                    if s.out.capacity() < ids.capacity() {
                        s.out = ids;
                    }
                }
            });
        }
        res
    }

    /// The ids of each text of a batch, special tokens included: some buffers
    /// with the ends of their rows. Of long texts maybe only the first (`true`:
    /// the last) `trunc_cap` tokens or somewhat more. `batch` is `texts` if they
    /// are plain `str`s.
    fn capped_chunks<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        batch: Option<FastBatch<'py>>,
        trunc_cap: Option<(usize, bool)>,
        num_threads: usize,
    ) -> PyResult<Vec<(Vec<u32>, Vec<usize>)>> {
        let fast_chunks: Option<Vec<(Vec<u32>, Vec<usize>)>> =
            if let Some(batch) = batch {
                if !batch.has_bytes {
                    let early_exit_worthy = trunc_cap.is_some_and(|c| Self::early_worthy(c, batch.max_len));
                    let slice = &batch.items;
                    let (total_len, work) = (batch.total_len, batch.work);
                    if self.normalizer.is_ascii_identity()
                        && self.items_pipe_ok()
                        && self.whole_docs(&batch, num_threads, 8)
                        && !early_exit_worthy
                    {
                        let res = self.maybe_detach(py, work, || {
                            self.encode_fast_short_t::<u32, true>(slice, total_len, work, num_threads, true)
                        });
                        match res {
                            Ok((data, counts)) => {
                                drop(batch);
                                Some(vec![(data, row_ends(counts))])
                            }
                            Err(b) => return Err(bad_fast_to_pyerr(py, &batch, b)),
                        }
                    } else {
                        let detach_work = trunc_cap.map_or(work, |c| work.min(Self::read_limit(c).saturating_mul(4 * batch.items.len())));
                        let res = self.maybe_detach(py, detach_work, || {
                            self.encode_fast_items_flat_cap(slice, work, num_threads, true, trunc_cap)
                        });
                        match res {
                            Ok(c) => {
                                drop(batch);
                                Some(c)
                            }
                            Err(b) => return Err(bad_fast_to_pyerr(py, &batch, b)),
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };

        Ok(if let Some(c) = fast_chunks {
            c
        } else {
            const FLAT_SERIAL_MAX: usize = 131_072;
            no_single_text(texts)?;
            let texts: Vec<PyText> = texts.extract()?;
            let wide = wide_texts(py, &texts, num_threads)?;
            let views = text_views(&texts, &wide);
            let total: usize = views.iter().map(|t| t.len()).sum();
            let eff_work: usize = match trunc_cap {
                Some((cap, left)) => {
                    let lim = if left {
                        cap.saturating_mul(8).saturating_add(512)
                    } else {
                        cap.saturating_mul(6).saturating_add(128)
                    };
                    views.iter().map(|t| t.len().min(lim)).sum()
                }
                None => total,
            };
            let nrows = views.len();
            if num_threads == 1 || nrows <= 1 || !parallel_ok() || eff_work < FLAT_SERIAL_MAX {
                let one = self.maybe_detach(py, eff_work, || {
                    self.encode_special_serial_flat_cap(&views, total, trunc_cap)
                });
                vec![one]
            } else {
                py.detach(|| self.encode_special_par_chunks_cap(&views, num_threads, trunc_cap))
            }
        })
    }

    /// Build Python `list[list[int]]` rows (and optionally all-1s `attention_mask`
    /// rows) from special-token-aware encoded texts in one Rust pass.
    #[allow(clippy::too_many_arguments)]
    fn build_special_post_lists<'py>(
        &self,
        py: Python<'py>,
        texts_obj: &Bound<'py, PyAny>,
        prefix: &[u32],
        suffix: &[u32],
        budget: Option<usize>,
        trunc_left: bool,
        want_mask: bool,
        num_threads: usize,
    ) -> PyResult<(Bound<'py, PyList>, Option<Bound<'py, PyList>>)> {
        // Universal FastBatch path: extracts list/tuple of str ONCE (zero PyIter_Next,
        // zero Vec<PyText>, zero GIL wide transcoding). Uses the super-pipelined
        // `encode_fast_short_t` on BlockScan + ASCII-identity short docs, and the
        // flat chunk engine on all other models (Cjk, SpFastMeta, Pipe, NFC) and
        // O(cap) early-exit truncation batches!
        let trunc_cap = budget.map(|cap| (cap, trunc_left));
        // a single text needs none of this
        if let Some(item) = only_str(texts_obj) {
            // (up to 4 bytes per character)
            if num_threads == 0 || item.len()? < SPLIT_MIN / 4 {
                let (ids, ones) = self.one_row_of(py, &item, RowFrame { prefix, suffix, budget, trunc_left, mask: want_mask, early: false })?;
                return Ok((PyList::new(py, [ids])?, ones.map(|m| PyList::new(py, [m])).transpose()?));
            }
        }
        type FlatChunks = Vec<(Vec<u32>, Vec<usize>)>;
        let fast_res: Option<(usize, FlatChunks)> =
            if let Some(batch) = try_extract_fast_batch(py, texts_obj) {
                if !batch.has_bytes {
                    let early_exit_worthy = trunc_cap.is_some_and(|c| Self::early_worthy(c, batch.max_len));
                    #[cfg(not(any(PyPy, GraalPy)))]
                    if early_exit_worthy || (self.normalizer.is_ascii_identity() && self.items_pipe_ok() && self.whole_docs(&batch, num_threads, 1)) {
                        let frame = RowFrame { prefix, suffix, budget, trunc_left, mask: want_mask, early: early_exit_worthy };
                        if let Some(res) = self.encode_fast_short_lists::<true>(py, &batch, num_threads, frame) {
                            return res.map_err(|b| bad_fast_to_pyerr(py, &batch, b));
                        }
                    }
                    let slice = &batch.items;
                    let (total_len, work) = (batch.total_len, batch.work);
                    let nrows = slice.len();
                    if self.normalizer.is_ascii_identity()
                        && self.items_pipe_ok()
                        && self.whole_docs(&batch, num_threads, 8)
                        && !early_exit_worthy
                    {
                        let res = self.maybe_detach(py, work, || {
                            self.encode_fast_short_t::<u32, true>(slice, total_len, work, num_threads, true)
                        });
                        match res {
                            Ok((data, counts)) => {
                                drop(batch);
                                Some((nrows, vec![(data, row_ends(counts))]))
                            }
                            Err(b) => return Err(bad_fast_to_pyerr(py, &batch, b)),
                        }
                    } else {
                        let detach_work = trunc_cap.map_or(work, |c| work.min(Self::read_limit(c).saturating_mul(4 * batch.items.len())));
                        let res = self.maybe_detach(py, detach_work, || {
                            self.encode_fast_items_flat_cap(slice, work, num_threads, true, trunc_cap)
                        });
                        match res {
                            Ok(chunks) => {
                                drop(batch);
                                Some((nrows, chunks))
                            }
                            Err(b) => return Err(bad_fast_to_pyerr(py, &batch, b)),
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };

        let (nrows, chunks): (usize, FlatChunks) = if let Some(v) = fast_res {
            v
        } else {
            const FLAT_SERIAL_MAX: usize = 131_072;
            let texts: Vec<PyText> = texts_obj.extract()?;
            let wide = wide_texts(py, &texts, num_threads)?;
            let views = text_views(&texts, &wide);
            let total: usize = views.iter().map(|t| t.len()).sum();
            let eff_work: usize = match trunc_cap {
                Some((cap, left)) => {
                    let lim = if left {
                        cap.saturating_mul(8).saturating_add(512)
                    } else {
                        cap.saturating_mul(6).saturating_add(128)
                    };
                    views.iter().map(|t| t.len().min(lim)).sum()
                }
                None => total,
            };
            let nrows = views.len();
            let chunks =
                if num_threads == 1 || nrows <= 1 || !parallel_ok() || eff_work < FLAT_SERIAL_MAX {
                    let one = self.maybe_detach(py, eff_work, || {
                        self.encode_special_serial_flat_cap(&views, total, trunc_cap)
                    });
                    vec![one]
                } else {
                    py.detach(|| self.encode_special_par_chunks_cap(&views, num_threads, trunc_cap))
                };
            (nrows, chunks)
        };

        let ints = self.ints(py);
        // Build a 1-element template list `[1]` once when `want_mask` is set:
        // `PySequence_Repeat([1], n)` hits CPython's C `list_repeat` fast path,
        // which allocates via `PyMem_Malloc` (avoiding `PyList_New`'s redundant
        // `calloc` zero-fill), updates `1`'s refcount at most once (or zero
        // times when immortal on 3.12+), and fills the buffer in a tight loop.
        let one_list = if want_mask {
            unsafe {
                let l = pyo3::ffi::PyList_New(1);
                assert!(!l.is_null(), "list alloc");
                let one_ptr = pyo3::ffi::PyLong_FromLong(1);
                pyo3::ffi::PyList_SET_ITEM(l, 0, one_ptr);
                l
            }
        } else {
            std::ptr::null_mut()
        };
        // SAFETY: each new list's slots are filled exactly once with owned refs.
        unsafe {
            let outer = pyo3::ffi::PyList_New(nrows as pyo3::ffi::Py_ssize_t);
            assert!(!outer.is_null(), "list alloc");
            let m_outer = if want_mask {
                let p = pyo3::ffi::PyList_New(nrows as pyo3::ffi::Py_ssize_t);
                assert!(!p.is_null(), "list alloc");
                p
            } else {
                std::ptr::null_mut()
            };
            let mut r = 0usize;
            for (flat_buf, flat_ends) in &chunks {
                let mut start = 0usize;
                for &end in flat_ends {
                    let c = &flat_buf[start..end];
                    start = end;
                    let keep = budget.map_or(c.len(), |b| c.len().min(b));
                    let content: &[u32] =
                        if trunc_left { &c[c.len() - keep..] } else { &c[..keep] };
                    let n = prefix.len() + content.len() + suffix.len();
                    let inner = pyo3::ffi::PyList_New(n as pyo3::ffi::Py_ssize_t);
                    assert!(!inner.is_null(), "list alloc");
                    untrack_int_list(inner);
                    if !prefix.is_empty() {
                        Self::fill_pylist_prefetched(ints, prefix, inner, 0);
                    }
                    Self::fill_pylist_prefetched(ints, content, inner, prefix.len());
                    if !suffix.is_empty() {
                        Self::fill_pylist_prefetched(ints, suffix, inner, prefix.len() + content.len());
                    }
                    pyo3::ffi::PyList_SET_ITEM(outer, r as pyo3::ffi::Py_ssize_t, inner);
                    if !m_outer.is_null() {
                        let m_inner = pyo3::ffi::PySequence_Repeat(one_list, n as pyo3::ffi::Py_ssize_t);
                        assert!(!m_inner.is_null(), "list alloc");
                        untrack_int_list(m_inner);
                        pyo3::ffi::PyList_SET_ITEM(m_outer, r as pyo3::ffi::Py_ssize_t, m_inner);
                    }
                    r += 1;
                }
            }
            if !one_list.is_null() {
                pyo3::ffi::Py_DECREF(one_list);
            }
            let seqs = Bound::from_owned_ptr(py, outer).cast_into_unchecked();
            let masks = if m_outer.is_null() {
                None
            } else {
                Some(Bound::from_owned_ptr(py, m_outer).cast_into_unchecked())
            };
            Ok((seqs, masks))
        }
    }

    fn apply_warmup_arg(&self, py: Python<'_>, warmup: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        if let Some(w) = warmup {
            if w.is_instance_of::<pyo3::types::PyBool>() {
                if w.extract::<bool>()? {
                    self.warmup(py, None, 0)?;
                }
            } else if !w.is_none() {
                self.warmup(py, Some(w), 0)?;
            }
        }
        Ok(())
    }

    fn encode_to_token_buffer<'py, O: OutTok>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        num_threads: usize,
        separator: Option<&[u8]>,
        wrap: impl FnOnce(Vec<O>) -> TokenBuffer,
    ) -> PyResult<(TokenBuffer, Vec<usize>)> {
        if separator.is_none() && self.normalizer.is_ascii_identity() && self.items_pipe_ok() {
            if let Some(batch) = try_extract_fast_batch(py, texts) {
                if self.whole_docs(&batch, num_threads, 8) {
                    let slice = &batch.items;
                    let (total_len, work) = (batch.total_len, batch.work);
                    let res = py.detach(|| self.encode_fast_short_t::<O, false>(slice, total_len, work, num_threads, true));
                    let (d, c) = match res {
                        Ok(v) => v,
                        Err(b) => return Err(bad_fast_to_pyerr(py, &batch, b)),
                    };
                    drop(batch);
                    return Ok((wrap(d), c));
                }
            }
        }
        no_single_text(texts)?;
        let texts: Vec<TextArg> = texts.extract()?;
        let stream_wide = self.stream_wide_ok(separator);
        let wide = if stream_wide { WideCopies::default() } else { wide_args(py, &texts, num_threads)? };
        let res = py.detach(|| self.encode_batch_sep_t::<O>(&texts, &wide, stream_wide, num_threads, true, separator));
        let (d, c) = match res {
            Ok(v) => v,
            Err(Ok(b)) => return Err(bad_input_to_pyerr(py, &texts, b)),
            Err(Err(e)) => return Err(e),
        };
        Ok((wrap(d), c))
    }

    /// Encode or count raw UTF-8 bytes (e.g. an mmap'd file) with optional
    /// document separator, releasing the GIL in the caller.
    fn encode_raw_bytes_sep_t<O: OutTok>(
        &self,
        raw: &[u8],
        num_threads: usize,
        want_output: bool,
        sep: Option<&[u8]>,
    ) -> Result<(Vec<O>, Vec<usize>), Result<BadInput, String>> {
        if let Some(sep) = sep {
            if sep.is_empty() {
                return Err(Err("separator must not be empty".to_string()));
            }
            if self.normalizer.is_identity() && self.items_pipe_ok() && raw.len() >= (1 << 18) {
                return self.encode_fused_sep_t::<O>(raw, sep, false, num_threads, want_output).map_err(Ok);
            }
            let allow_raw = self.normalizer.is_identity() || self.parallel_unicode_norm();
            let spans = split_on(raw, sep, num_threads);
            if allow_raw {
                let src: Vec<Src<'_>> = spans.into_iter().map(|(a, b)| Src::Raw(&raw[a..b])).collect();
                return self.encode_src_t::<O>(&src, num_threads, want_output).map_err(Ok);
            }
            let mut src = Vec::with_capacity(spans.len());
            for (idx, (a, b)) in spans.into_iter().enumerate() {
                match simdutf8::basic::from_utf8(&raw[a..b]) {
                    Ok(s) => src.push(Src::Str(s)),
                    Err(_) => return Err(Ok(BadInput::Bytes(idx))),
                }
            }
            return self.encode_src_t::<O>(&src, num_threads, want_output).map_err(Ok);
        }
        let allow_raw = self.normalizer.is_identity() || self.parallel_unicode_norm();
        if allow_raw {
            return self.encode_src_t::<O>(&[Src::Raw(raw)], num_threads, want_output).map_err(Ok);
        }
        match simdutf8::basic::from_utf8(raw) {
            Ok(s) => self.encode_src_t::<O>(&[Src::Str(s)], num_threads, want_output).map_err(Ok),
            Err(_) => Err(Ok(BadInput::Bytes(0))),
        }
    }

    #[inline]
    fn count_ordinary_one(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        if text.len() >= SPLIT_MIN && self.splittable() {
            return self.encode_direct(&[text], 0, false).1[0];
        }
        #[cfg(target_arch = "x86_64")]
        if text.len() >= WIDE_MIN_BYTES && self.items_pipe_ok() && self.normalizer.is_identity() && text.len() <= u32::MAX as usize && Self::wide_on() {
            return self.with_scratch(|s| {
                let mut count = [0usize];
                let mut run = engine::WideRun::new(self, s);
                run.add::<false>(text.as_bytes(), 0, text.len(), false, 0, s, &mut count);
                run.finish::<false>(s, &mut count);
                count[0]
            });
        }
        if text.len() >= 1024 && self.items_pipe_ok() && self.normalizer.is_identity() && text.len() <= u32::MAX as usize {
            let bytes = text.as_bytes();
            let n = bytes.len();
            return self.with_scratch(|s| {
                const CAP: usize = 256;
                let mut ends = [0u32; CAP + blockscan::SCAN_SLACK];
                let mut buf = [std::mem::MaybeUninit::<PipeRec>::uninit(); CAP + blockscan::SCAN_SLACK + X86_PF_DIST];
                let mut scan = blockscan::Scan::new(0);
                let mut a = 0usize;
                let mut total = 0usize;
                loop {
                    let k = scan.fill(self.kind, bytes, n, &mut ends, 0, CAP);
                    if k == 0 {
                        break;
                    }
                    let view = self.learned.view();
                    let lview = self.long_table.view();
                    let first_a = a;
                    a = Self::fill_recs(bytes, &ends, 0, k, a, buf.as_mut_ptr(), view, lview);
                    Self::prime_pipe_prefetch(&mut buf, k);
                    total += self.flush_recs_count(bytes, n, buf.as_ptr() as *const PipeRec, k, &ends[..k], first_a, s, view, lview);
                }
                total
            });
        }
        self.with_scratch(|s| {
            s.out.clear();
            self.encode_into(text, Merge::Auto, true, s);
            s.out.len()
        })
    }

    /// The number of tokens of a text that is the only one of a call.
    fn count_alone(&self, text: &str, special: bool) -> usize {
        if self.split_one(text.len()) {
            if let Some((_, n)) = self.encode_shared(text, special, false) {
                return n;
            }
        }
        if special { self.count_special_one(text) } else { self.count_ordinary_one(text) }
    }

    #[inline]
    fn count_special_one(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        if self.special_ac.is_none() || self.special_prefilter.find_first(text.as_bytes()).is_none() {
            return self.count_ordinary_one(text);
        }
        self.with_scratch(|s| {
            s.out.clear();
            self.encode_special_into(text, s);
            s.out.len()
        })
    }
    /// Construct `Tokenizer` from the parallel zero-malloc fast JSON loader.
    fn from_fast_loaded(
        path: &str,
        c2b: [u16; 324],
        allow_par: bool,
        fl: fast_load::FastLoadedTokenizer,
    ) -> PyResult<Self> {
        let norm_val = &fl.normalizer;
        let pre = &fl.pre_tokenizer;
        let dec_val = &fl.decoder;

        if let Some(ref mt) = fl.model_type {
            if mt != "BPE" {
                return Err(PyValueError::new_err(format!(
                    "unsupported model type {mt:?}: tuetoken only supports BPE models"
                )));
            }
        } else if !fl.has_merges {
            return Err(PyValueError::new_err(
                "unsupported non-BPE model (missing merges): tuetoken only supports BPE models",
            ));
        }
        if let Some(ref pfx) = fl.continuing_subword_prefix {
            if !pfx.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "unsupported BPE continuing_subword_prefix {pfx:?}"
                )));
            }
        }
        let eow_suffix = fl.end_of_word_suffix.filter(|s| !s.is_empty());

        let normalizer = norm::Normalizer::from_json(norm_val).map_err(|t| {
            PyValueError::new_err(format!(
                "unsupported normalizer stage {t:?}: this model rewrites text in a \
                 way tuetoken does not reproduce"
            ))
        })?;

        let byte_fallback = fl.byte_fallback;
        let decode_strip_space = detect_decode_strip(dec_val);
        let prepend_scheme_str = detect_prepend_scheme_str(pre, norm_val);
        let post_processor_json = fl
            .post_processor
            .as_ref()
            .filter(|v| !v.is_null())
            .and_then(|v| serde_json::to_string(v).ok());

        let (kind, fast_pretok, pretok_pipe) = if !byte_fallback && is_cjk_pretok(pre) {
            (Pretok::Word(false), FastPretok::Cjk, None)
        } else if let Some(k) = (!byte_fallback).then(|| detect_pretok(pre)).flatten() {
            (k, FastPretok::BlockScan, None)
        } else {
            if !byte_fallback
                && !contains_bytelevel(pre, "pretokenizers")
                && !contains_bytelevel(dec_val, "decoders")
            {
                return Err(PyValueError::new_err(
                    "unsupported pre_tokenizer (expected ByteLevel or byte_fallback)",
                ));
            }
            match pretok_pipe::PretokPipe::from_json(pre)
                .map_err(|e| PyValueError::new_err(format!("{e} (refusing to mistokenize)")))?
            {
                Some(pipe) => (Pretok::Word(false), FastPretok::Pipe, Some(pipe)),
                None => (Pretok::Word(false), FastPretok::WholeText, None),
            }
        };
        let ignore_merges = fl.ignore_merges;

        let meta_split_cand: Option<char> = if byte_fallback && !ignore_merges && eow_suffix.is_none()
        {
            if let Some(ref pipe) = pretok_pipe {
                if let Some(rep) = pipe.single_unsplit_metaspace() {
                    Some(rep)
                } else if normalizer.replaces_space_with('\u{2581}')
                    && pre.get("type").and_then(|v| v.as_str()) == Some("Split")
                    && pre.get("pattern").and_then(|p| p.get("String")).and_then(|v| v.as_str())
                        == Some(" ")
                    && pre.get("behavior").and_then(|v| v.as_str()) == Some("MergedWithPrevious")
                    && !pre.get("invert").and_then(|v| v.as_bool()).unwrap_or(false)
                {
                    Some('\u{2581}')
                } else {
                    None
                }
            } else if normalizer.replaces_space_with('\u{2581}') {
                Some('\u{2581}')
            } else {
                None
            }
        } else {
            None
        };

        let vocab_size = fl.vocab_size;
        let mut added_meta: Vec<(String, u32, bool, bool, bool)> = Vec::with_capacity(fl.added_tokens.len());
        let mut single_word = None;
        for at in fl.added_tokens {
            if let Some(id) = at.id {
                if let Some(content) = at.content {
                    if at.single_word {
                        single_word = Some(content.clone());
                    }
                    added_meta.push((content, id as u32, at.special, at.lstrip, at.rstrip));
                }
            }
        }

        let mut byte_arena = fl.byte_arena;
        let mut byte_span = fl.byte_span;
        let canonical = fl.canonical;
        let has_internal_ms = fl.has_internal_ms;
        let mut special_skip_mask = vec![false; vocab_size];
        for (content, id, sp, _, _) in &added_meta {
            let id = *id as usize;
            if id < vocab_size {
                if *sp {
                    special_skip_mask[id] = true;
                }
                if byte_span[id].1 == 0 {
                    let start = byte_arena.len() as u32;
                    byte_arena.extend_from_slice(content.as_bytes());
                    byte_span[id] = (start, content.len() as u32);
                }
            }
        }

        let mut singleton = [-1i32; 256];
        let mut singleton_canon = [false; 256];
        for id in 0..vocab_size {
            let (off, len) = byte_span[id];
            if len == 1 {
                let bv = byte_arena[off as usize] as usize;
                let canon = canonical[id];
                if singleton[bv] < 0
                    || (canon && !singleton_canon[bv])
                    || (canon == singleton_canon[bv] && (id as i32) < singleton[bv])
                {
                    singleton[bv] = id as i32;
                    singleton_canon[bv] = canon;
                }
            }
        }

        let merges = fl.merges;
        let check_meta_and_mono = || {
            let sp_info = analyze_sp_cross_prev(
                meta_split_cand,
                &merges,
                &has_internal_ms,
                &byte_arena,
                &byte_span,
            );
            let mut produce_max: Vec<i64> = vec![-1; vocab_size];
            let mut consume_min: Vec<i64> = vec![i64::MAX; vocab_size];
            let mut len_ok = !byte_fallback
                && fl.singleton_eow.is_none()
                && singleton.iter().enumerate().all(|(b, &sid)| {
                    // Bytes 0xC0, 0xC1, 0xF5..=0xFF can never appear in valid UTF-8 `&str`
                    // (RFC 3629); models like Falcon-H1 omit those 13 impossible bytes.
                    matches!(b, 0xC0 | 0xC1 | 0xF5..=0xFF)
                        || (sid >= 0 && (sid as usize) < vocab_size && byte_span[sid as usize].1 == 1)
                });
            for (i, &(a, b, t)) in merges.iter().enumerate() {
                let i = i as i64;
                let (au, bu, tu) = (a as usize, b as usize, t as usize);
                if tu < vocab_size {
                    produce_max[tu] = produce_max[tu].max(i);
                }
                if au < vocab_size {
                    consume_min[au] = consume_min[au].min(i);
                }
                if bu < vocab_size {
                    consume_min[bu] = consume_min[bu].min(i);
                }
                if len_ok
                    && (au >= vocab_size
                        || bu >= vocab_size
                        || tu >= vocab_size
                        || byte_span[tu].1 != byte_span[au].1 + byte_span[bu].1)
                {
                    len_ok = false;
                }
            }
            let mono = (0..vocab_size).all(|t| produce_max[t] < 0 || consume_min[t] > produce_max[t]);
            (sp_info, mono, len_ok)
        };
        let (mut map, ((safe_meta_split, sp_split_ok, sp_cross_prev), monotonic, byte_len_exact)) = if allow_par {
            rayon::join(
                || bpe::MergeMap::new_with_opts(&merges, true, byte_fallback),
                check_meta_and_mono,
            )
        } else {
            (bpe::MergeMap::new_with_opts(&merges, false, byte_fallback), check_meta_and_mono())
        };

        let short_in_ct = !byte_fallback && fl.singleton_eow.is_none();
        let ignore_lookup = if ignore_merges {
            let mut m: FxHashMap<Box<[u8]>, u32> = FxHashMap::default();
            for (id, &(off, len)) in byte_span.iter().enumerate() {
                let lu = len as usize;
                if lu > 0 && (!short_in_ct || lu > chunk_table::MAX_KEY) {
                    let b = &byte_arena[off as usize..(off + len) as usize];
                    m.entry(b.to_vec().into_boxed_slice()).or_insert(id as u32);
                }
            }
            if m.is_empty() { None } else { Some(m) }
        } else {
            None
        };

        let mut singleton_u32 = [0u32; 256];
        for b in 0..256 {
            if singleton[b] >= 0 {
                singleton_u32[b] = singleton[b] as u32;
            }
        }
        let byte_fast = !byte_fallback
            && fl.singleton_eow.is_none()
            && map.init_byte_tables(&singleton, &merges, monotonic);

        let sp_fast_meta = detect_sp_fast_meta(
            byte_fallback,
            ignore_merges,
            fl.singleton_eow.is_some(),
            sp_split_ok,
            &normalizer,
            pretok_pipe.as_ref(),
            pre,
        );
        let sp_has_cross = sp_cross_prev != [0u64; 4];
        let sp_rep_id = fl.char_map.get(&('\u{2581}' as u32)).map(|&x| x as i32).unwrap_or(-1);

        #[cfg(target_arch = "x86_64")]
        let x16 = if byte_fast { map.x16_tables(&singleton_u32) } else { None };
        let mut tk = Tokenizer {
            kind,
            fast_pretok,
            singleton,
            singleton_u32,
            #[cfg(target_arch = "x86_64")]
            x16,
            singleton_eow: fl.singleton_eow,
            byte_fast,
            map,
            raw_merges: merges,
            stream: OnceLock::new(),
            char_fold: OnceLock::new(),
            cut: OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            pair_cuts: OnceLock::new(),
            byte_arena,
            byte_span,
            c2b,
            ignore_merges,
            ignore_lookup,
            vocab_size,
            normalizer,
            pretok_pipe,
            byte_fallback,
            safe_meta_split,
            sp_fast_meta,
            sp_cross_prev,
            sp_has_cross,
            sp_rep_id,
            char_ascii: fl.char_ascii,
            char_map: fl.char_map,
            decode_strip_space,
            source_path: path.to_string(),
            is_byte_level: !byte_fallback,
            byte_len_exact,
            monotonic,
            special_ac: None,
            special_prefilter: SpecialPrefilter::None,
            special_ids: Vec::new(),
            special_lstrip: Vec::new(),
            special_rstrip: Vec::new(),
            special_max_len: 0,
            special_cut: false,
            special_skip_mask,
            whisper_ts_begin: u32::MAX,
            whisper_sop_id: u32::MAX,
            whisper_sot_id: u32::MAX,
            prepend_scheme: 0,
            chunk_table: chunk_table::ChunkTable::empty(),
            uid: NEXT_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            learned: chunk_table::SharedTable::new(DEFAULT_CACHE_MIB),
            long_table: chunk_table::SharedLongTable::new(DEFAULT_CACHE_MIB / 4),
            spill: chunk_table::SpillMap::new((DEFAULT_CACHE_MIB << 20) / 4),
            door: chunk_table::Doorkeeper::new(),
            int_table: OnceLock::new(),
            decode_table: OnceLock::new(),
            wide_decode: OnceLock::new(),
            wide_toks: Default::default(),
            auto_meta: AutoMeta {
                added_tokens: added_meta,
                post_processor_json,
                prepend_scheme: prepend_scheme_str,
                known_token_ids: fl.known_token_ids,
                single_word,
            },
        };
        tk.build_chunk_table();
        Ok(tk)
    }

    /// Build Python `(list[int], list[tuple[int, int]])` directly via CPython C-API:
    /// - `ids_list`: 2-stage prefetched cached `int_table` (`to_pylist`)
    /// - `offsets_list`: contiguous byte spans reconstructed from `self.byte_span[t].1`
    ///   with adjacent `PyLong` sharing (`prev_obj` reused via `Py_INCREF` as the next
    ///   tuple's start element — halving `PyLong` allocations and avoiding any
    ///   intermediate `Vec<(usize, usize)>`).
    fn build_offsets_pytuple<'py>(
        &self,
        py: Python<'py>,
        ids: &[u32],
    ) -> PyResult<Bound<'py, PyTuple>> {
        use pyo3::ffi;
        let ids_list = self.to_pylist(py, ids);
        let n = ids.len();
        let spans_ptr = unsafe { ffi::PyList_New(n as ffi::Py_ssize_t) };
        if spans_ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        let span_tbl = self.byte_span.as_ptr();
        let tbl_len = self.byte_span.len();
        let mut pos = 0usize;
        let mut prev_obj = if n > 0 {
            unsafe { ffi::PyLong_FromSize_t(0) }
        } else {
            std::ptr::null_mut()
        };
        if n > 0 && prev_obj.is_null() {
            unsafe { ffi::Py_DECREF(spans_ptr) };
            return Err(PyErr::fetch(py));
        }
        unsafe {
            let items = (*(spans_ptr as *mut ffi::PyListObject)).ob_item;
            for (i, &tid) in ids.iter().enumerate() {
                let iu = tid as usize;
                let len = if iu < tbl_len { (*span_tbl.add(iu)).1 as usize } else { 0 };
                pos += len;
                let next_obj = ffi::PyLong_FromSize_t(pos);
                let tup = ffi::PyTuple_New(2);
                if next_obj.is_null() || tup.is_null() {
                    if !next_obj.is_null() {
                        ffi::Py_DECREF(next_obj);
                    }
                    if !tup.is_null() {
                        ffi::Py_DECREF(tup);
                    }
                    ffi::Py_DECREF(prev_obj);
                    ffi::Py_DECREF(spans_ptr);
                    return Err(PyErr::fetch(py));
                }
                ffi::PyTuple_SET_ITEM(tup, 0, prev_obj); // steals prev_obj
                ffi::Py_INCREF(next_obj);
                ffi::PyTuple_SET_ITEM(tup, 1, next_obj); // steals 1 ref; we retain 1 ref
                *items.add(i) = tup;
                prev_obj = next_obj;
            }
            if !prev_obj.is_null() {
                ffi::Py_DECREF(prev_obj);
            }
        }
        let spans_list: Bound<'py, PyList> =
            unsafe { Bound::from_owned_ptr(py, spans_ptr).cast_into_unchecked() };
        PyTuple::new(py, [ids_list.into_any(), spans_list.into_any()])
    }
}

type AutoMetaTuple =
    (Vec<(String, u32, bool, bool, bool)>, Option<String>, String, Vec<(String, u32)>, Option<String>);

#[pymethods]
impl Tokenizer {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        // Zero-copy mmap from OS page cache (falls back to fs::read for pipes/special files),
        // eliminating a 12–33 MB heap alloc + memcpy + page reclaim on every load.
        let file_bytes = FileBytes::open(std::path::Path::new(path))
            .map_err(|e| PyValueError::new_err(format!("cannot read {path}: {e}")))?;
        let raw_bytes = file_bytes.as_slice();
        let allow_par = parallel_ok();
        let utf8_ok = if allow_par && raw_bytes.len() >= (1 << 20) {
            const PIECE: usize = 1 << 20;
            let mut cuts = Vec::with_capacity(raw_bytes.len() / PIECE + 2);
            cuts.push(0usize);
            let mut p = PIECE;
            while p < raw_bytes.len() {
                while p < raw_bytes.len() && (raw_bytes[p] & 0xC0) == 0x80 {
                    p += 1;
                }
                cuts.push(p);
                p += PIECE;
            }
            cuts.push(raw_bytes.len());
            cuts.dedup();
            cuts.par_windows(2)
                .all(|w| simdutf8::basic::from_utf8(&raw_bytes[w[0]..w[1]]).is_ok())
        } else {
            simdutf8::basic::from_utf8(raw_bytes).is_ok()
        };
        if !utf8_ok {
            simdutf8::basic::from_utf8(raw_bytes)
                .map_err(|e| PyValueError::new_err(format!("cannot read {path}: invalid UTF-8: {e}")))?;
        }
        // SAFETY: UTF-8 validity verified immediately above across the entire buffer.
        let data = unsafe { std::str::from_utf8_unchecked(raw_bytes) };

        let c2b = bytes_to_unicode_table();
        let detect_meta_cand = |pre: &Value, norm_val: &Value, byte_fallback: bool, ignore_merges: bool, has_eow: bool| -> Option<char> {
            if !byte_fallback || ignore_merges || has_eow {
                return None;
            }
            let normalizer = norm::Normalizer::from_json(norm_val).ok()?;
            let pipe = pretok_pipe::PretokPipe::from_json(pre).ok()?;
            if let Some(ref p) = pipe {
                if let Some(rep) = p.single_unsplit_metaspace() {
                    return Some(rep);
                }
                if normalizer.replaces_space_with('\u{2581}')
                    && pre.get("type").and_then(|v| v.as_str()) == Some("Split")
                    && pre.get("pattern").and_then(|p| p.get("String")).and_then(|v| v.as_str()) == Some(" ")
                    && pre.get("behavior").and_then(|v| v.as_str()) == Some("MergedWithPrevious")
                    && !pre.get("invert").and_then(|v| v.as_bool()).unwrap_or(false)
                {
                    return Some('\u{2581}');
                }
                None
            } else if normalizer.replaces_space_with('\u{2581}') {
                Some('\u{2581}')
            } else {
                None
            }
        };

        if let Some(fl) = fast_load::try_load_fast(
            raw_bytes,
            &c2b,
            allow_par,
            decode_bytelevel_into,
            decode_byte_fallback_into,
            detect_meta_cand,
        ) {
            return Self::from_fast_loaded(path, c2b, allow_par, fl);
        }

        let raw: RawTokenizerJson<'_> = serde_json::from_str(data)
            .map_err(|e| PyValueError::new_err(format!("bad JSON: {e}")))?;
        let model = raw.model.ok_or_else(|| PyValueError::new_err("no model"))?;
        let norm_val = raw.normalizer.as_ref().unwrap_or(&Value::Null);
        let pre = raw.pre_tokenizer.as_ref().unwrap_or(&Value::Null);
        let dec_val = raw.decoder.as_ref().unwrap_or(&Value::Null);

        // Fail closed on non-BPE models (WordPiece, Unigram, WordLevel, ...).
        if let Some(ref mt) = model.model_type {
            if mt != "BPE" {
                return Err(PyValueError::new_err(format!(
                    "unsupported model type {mt:?}: tuetoken only supports BPE models"
                )));
            }
        } else if !model.has_merges {
            return Err(PyValueError::new_err(
                "unsupported non-BPE model (missing merges): tuetoken only supports BPE models",
            ));
        }
        if let Some(ref pfx) = model.continuing_subword_prefix {
            if !pfx.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "unsupported BPE continuing_subword_prefix {pfx:?}"
                )));
            }
        }
        let eow_suffix = model.end_of_word_suffix.filter(|s| !s.is_empty());

        // Composable HF normalizer pipeline — fails closed on unknown normalizer types
        // (e.g. BertNormalizer, Precompiled) rather than silently mistokenizing.
        let normalizer = norm::Normalizer::from_json(norm_val).map_err(|t| {
            PyValueError::new_err(format!(
                "unsupported normalizer stage {t:?}: this model rewrites text in a \
                 way tuetoken does not reproduce"
            ))
        })?;

        let byte_fallback = model.byte_fallback;
        let decode_strip_space = detect_decode_strip(dec_val);
        let prepend_scheme_str = detect_prepend_scheme_str(pre, norm_val);
        let post_processor_json = raw
            .post_processor
            .as_ref()
            .filter(|v| !v.is_null())
            .and_then(|v| serde_json::to_string(v).ok());

        // Pre-tokenizer dispatch:
        //   1. Fast hand-written SIMD `blockscan` / `cjk` machines (exact structural match).
        //   2. Universal composable `PretokPipe` for any other HF pre_tokenizer
        //      (Split, Digits, Punctuation, ByteLevel, Metaspace, Whitespace, ...).
        //   3. WholeText for `pre_tokenizer: null` / empty Sequence.
        //   4. Fail closed on any unrecognized pre_tokenizer stage.
        let (kind, fast_pretok, pretok_pipe) = if !byte_fallback && is_cjk_pretok(pre) {
            (Pretok::Word(false), FastPretok::Cjk, None)
        } else if let Some(k) = (!byte_fallback).then(|| detect_pretok(pre)).flatten() {
            (k, FastPretok::BlockScan, None)
        } else {
            if !byte_fallback
                && !contains_bytelevel(pre, "pretokenizers")
                && !contains_bytelevel(dec_val, "decoders")
            {
                return Err(PyValueError::new_err(
                    "unsupported pre_tokenizer (expected ByteLevel or byte_fallback)",
                ));
            }
            match pretok_pipe::PretokPipe::from_json(pre)
                .map_err(|e| PyValueError::new_err(format!("{e} (refusing to mistokenize)")))?
            {
                Some(pipe) => (Pretok::Word(false), FastPretok::Pipe, Some(pipe)),
                None => (Pretok::Word(false), FastPretok::WholeText, None),
            }
        };
        let ignore_merges = model.ignore_merges;

        // Candidate metaspace chunk-split character for unsplit byte_fallback models
        // (e.g. Mistral-7B-v0.3, Phi-3.5, Yi-1.5, Gemma-2/3, ERNIE-4.5). Verified
        // mathematically against `merges` below before enabling.
        let meta_split_cand: Option<char> = if byte_fallback && !ignore_merges && eow_suffix.is_none()
        {
            if let Some(ref pipe) = pretok_pipe {
                if let Some(rep) = pipe.single_unsplit_metaspace() {
                    Some(rep)
                } else if normalizer.replaces_space_with('\u{2581}')
                    && pre.get("type").and_then(|v| v.as_str()) == Some("Split")
                    && pre.get("pattern").and_then(|p| p.get("String")).and_then(|v| v.as_str())
                        == Some(" ")
                    && pre.get("behavior").and_then(|v| v.as_str()) == Some("MergedWithPrevious")
                    && !pre.get("invert").and_then(|v| v.as_bool()).unwrap_or(false)
                {
                    Some('\u{2581}')
                } else {
                    None
                }
            } else if normalizer.replaces_space_with('\u{2581}') {
                Some('\u{2581}')
            } else {
                None
            }
        } else {
            None
        };

        let c2b = bytes_to_unicode_table();
        let vocab = model.vocab.ok_or_else(|| PyValueError::new_err("no vocab"))?;
        let mut vocab_size = (model.max_id as usize) + 1;

        // Collect added_tokens metadata + extend id space
        let mut added_meta: Vec<(String, u32, bool, bool, bool)> = Vec::new();
        let mut single_word = None;
        if let Some(arr) = raw.added_tokens {
            added_meta.reserve(arr.len());
            for at in arr {
                if let Some(id) = at.id {
                    vocab_size = vocab_size.max(id as usize + 1);
                    if let Some(content) = at.content {
                        if at.single_word {
                            single_word = Some(content.clone());
                        }
                        added_meta.push((content, id as u32, at.special, at.lstrip, at.rstrip));
                    }
                }
            }
        }

        // Snapshot common special-token ids from `vocab` so AutoTokenizer never
        // needs to re-parse the 12+ MB tokenizer.json in Python on construction.
        const KNOWN_TOKS: &[&str] = &[
            "<pad>", "[PAD]", "<|pad|>", "<|endoftext|>", "<s>", "</s>",
            "[CLS]", "[SEP]", "<unk>", "[UNK]", "<mask>", "[MASK]",
            "<|begin_of_text|>", "<|end_of_text|>", "<|im_start|>", "<|im_end|>",
        ];
        let mut known_token_ids: Vec<(String, u32)> = Vec::new();
        for &kt in KNOWN_TOKS {
            if let Some(&id) = vocab.get(kt) {
                known_token_ids.push((kt.to_string(), id));
            }
        }

        // Optional end-of-word singleton lookup table (e.g. CLIP's `</w>`).
        let singleton_eow: Option<[i32; 256]> = if let Some(ref suf) = eow_suffix {
            if byte_fallback {
                return Err(PyValueError::new_err(format!(
                    "unsupported end_of_word_suffix {suf:?} with byte_fallback"
                )));
            }
            let mut b2u = ['\0'; 256];
            for (cp, &bv) in c2b.iter().enumerate() {
                if bv != u16::MAX {
                    b2u[bv as usize] = char::from_u32(cp as u32).unwrap();
                }
            }
            let mut tbl = [-1i32; 256];
            let mut key = String::with_capacity(suf.len() + 4);
            for b in 0..256 {
                key.clear();
                key.push(b2u[b]);
                key.push_str(suf);
                if let Some(&id) = vocab.get(key.as_str()) {
                    tbl[b] = id as i32;
                }
            }
            Some(tbl)
        } else {
            None
        };

        // Stream decoded token bytes directly into ONE contiguous byte_arena
        // (eliminating 200K Vec<u8> heap allocations and SipHash lookups).
        let mut byte_arena: Vec<u8> = Vec::with_capacity(vocab.len() * 8);
        let mut byte_span: Vec<(u32, u32)> = vec![(0, 0); vocab_size];
        let mut canonical = vec![false; vocab_size];
        let mut has_internal_ms = if meta_split_cand.is_some() {
            vec![false; vocab_size]
        } else {
            Vec::new()
        };
        let mut char_ascii = [-1i32; 128];
        let mut char_map: FxHashMap<u32, u32> = FxHashMap::default();
        for (k, &id) in &vocab {
            let ks = k.as_str();
            if let Some(rep) = meta_split_cand {
                if ks.trim_start_matches(rep).contains(rep) {
                    has_internal_ms[id as usize] = true;
                }
            }
            let start = byte_arena.len() as u32;
            if byte_fallback {
                decode_byte_fallback_into(ks, &mut byte_arena);
            } else {
                decode_bytelevel_into(ks, &c2b, &mut byte_arena);
            }
            let len = byte_arena.len() as u32 - start;
            byte_span[id as usize] = (start, len);
            let mut chs = ks.chars();
            if let (Some(c), None) = (chs.next(), chs.next()) {
                if byte_fallback {
                    let cp = c as u32;
                    if cp < 128 {
                        char_ascii[cp as usize] = id as i32;
                    } else {
                        char_map.insert(cp, id);
                    }
                } else {
                    let cp = c as usize;
                    canonical[id as usize] = cp < 324 && c2b[cp] != u16::MAX;
                }
            }
        }
        drop(vocab);
        let mut special_skip_mask = vec![false; vocab_size];
        for (content, id, sp, _, _) in &added_meta {
            let id = *id as usize;
            if id < vocab_size {
                if *sp {
                    special_skip_mask[id] = true;
                }
                if byte_span[id].1 == 0 {
                    let start = byte_arena.len() as u32;
                    byte_arena.extend_from_slice(content.as_bytes());
                    byte_span[id] = (start, content.len() as u32);
                }
            }
        }

        let mut singleton = [-1i32; 256];
        let mut singleton_canon = [false; 256];
        for id in 0..vocab_size {
            let (off, len) = byte_span[id];
            if len == 1 {
                let bv = byte_arena[off as usize] as usize;
                let canon = canonical[id];
                if singleton[bv] < 0
                    || (canon && !singleton_canon[bv])
                    || (canon == singleton_canon[bv] && (id as i32) < singleton[bv])
                {
                    singleton[bv] = id as i32;
                    singleton_canon[bv] = canon;
                }
            }
        }

        let merges = model.merges;
        // Enable metaspace chunk-splitting (and guarded cross-space splitting for
        // models like Gemma-3 with rare cross-space merges such as `">▁</"`),
        // overlapped with MergeMap construction via rayon::join.
        let allow_par = parallel_ok();
        let check_meta_and_mono = || {
            let sp_info = analyze_sp_cross_prev(
                meta_split_cand,
                &merges,
                &has_internal_ms,
                &byte_arena,
                &byte_span,
            );
            let mut produce_max: Vec<i64> = vec![-1; vocab_size];
            let mut consume_min: Vec<i64> = vec![i64::MAX; vocab_size];
            let mut len_ok = !byte_fallback
                && singleton_eow.is_none()
                && singleton.iter().enumerate().all(|(b, &sid)| {
                    matches!(b, 0xC0 | 0xC1 | 0xF5..=0xFF)
                        || (sid >= 0 && (sid as usize) < vocab_size && byte_span[sid as usize].1 == 1)
                });
            for (i, &(a, b, t)) in merges.iter().enumerate() {
                let i = i as i64;
                let (au, bu, tu) = (a as usize, b as usize, t as usize);
                if tu < vocab_size {
                    produce_max[tu] = produce_max[tu].max(i);
                }
                if au < vocab_size {
                    consume_min[au] = consume_min[au].min(i);
                }
                if bu < vocab_size {
                    consume_min[bu] = consume_min[bu].min(i);
                }
                if len_ok
                    && (au >= vocab_size
                        || bu >= vocab_size
                        || tu >= vocab_size
                        || byte_span[tu].1 != byte_span[au].1 + byte_span[bu].1)
                {
                    len_ok = false;
                }
            }
            let mono = (0..vocab_size).all(|t| produce_max[t] < 0 || consume_min[t] > produce_max[t]);
            (sp_info, mono, len_ok)
        };
        let (mut map, ((safe_meta_split, sp_split_ok, sp_cross_prev), monotonic, byte_len_exact)) = if allow_par {
            rayon::join(
                || bpe::MergeMap::new_with_opts(&merges, true, byte_fallback),
                check_meta_and_mono,
            )
        } else {
            (bpe::MergeMap::new_with_opts(&merges, false, byte_fallback), check_meta_and_mono())
        };

        let short_in_ct = !byte_fallback && singleton_eow.is_none();
        let ignore_lookup = if ignore_merges {
            let mut m: FxHashMap<Box<[u8]>, u32> = FxHashMap::default();
            for (id, &(off, len)) in byte_span.iter().enumerate() {
                let lu = len as usize;
                if lu > 0 && (!short_in_ct || lu > chunk_table::MAX_KEY) {
                    let b = &byte_arena[off as usize..(off + len) as usize];
                    m.entry(b.to_vec().into_boxed_slice()).or_insert(id as u32);
                }
            }
            if m.is_empty() { None } else { Some(m) }
        } else {
            None
        };

        let mut singleton_u32 = [0u32; 256];
        for b in 0..256 {
            if singleton[b] >= 0 {
                singleton_u32[b] = singleton[b] as u32;
            }
        }
        let byte_fast = !byte_fallback
            && singleton_eow.is_none()
            && map.init_byte_tables(&singleton, &merges, monotonic);

        let sp_fast_meta = detect_sp_fast_meta(
            byte_fallback,
            ignore_merges,
            singleton_eow.is_some(),
            sp_split_ok,
            &normalizer,
            pretok_pipe.as_ref(),
            pre,
        );
        let sp_has_cross = sp_cross_prev != [0u64; 4];
        let sp_rep_id = char_map.get(&('\u{2581}' as u32)).map(|&x| x as i32).unwrap_or(-1);

        #[cfg(target_arch = "x86_64")]
        let x16 = if byte_fast { map.x16_tables(&singleton_u32) } else { None };
        let mut tk = Tokenizer {
            kind,
            fast_pretok,
            singleton,
            singleton_u32,
            #[cfg(target_arch = "x86_64")]
            x16,
            singleton_eow,
            byte_fast,
            map,
            raw_merges: merges,
            stream: OnceLock::new(),
            char_fold: OnceLock::new(),
            cut: OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            pair_cuts: OnceLock::new(),
            byte_arena,
            byte_span,
            c2b,
            ignore_merges,
            ignore_lookup,
            vocab_size,
            normalizer,
            pretok_pipe,
            byte_fallback,
            safe_meta_split,
            sp_fast_meta,
            sp_cross_prev,
            sp_has_cross,
            sp_rep_id,
            char_ascii,
            char_map,
            decode_strip_space,
            source_path: path.to_string(),
            is_byte_level: !byte_fallback,
            byte_len_exact,
            monotonic,
            special_ac: None,
            special_prefilter: SpecialPrefilter::None,
            special_ids: Vec::new(),
            special_lstrip: Vec::new(),
            special_rstrip: Vec::new(),
            special_max_len: 0,
            special_cut: false,
            special_skip_mask,
            whisper_ts_begin: u32::MAX,
            whisper_sop_id: u32::MAX,
            whisper_sot_id: u32::MAX,
            prepend_scheme: 0,
            chunk_table: chunk_table::ChunkTable::empty(),
            uid: NEXT_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            learned: chunk_table::SharedTable::new(DEFAULT_CACHE_MIB),
            long_table: chunk_table::SharedLongTable::new(DEFAULT_CACHE_MIB / 4),
            spill: chunk_table::SpillMap::new((DEFAULT_CACHE_MIB << 20) / 4),
            door: chunk_table::Doorkeeper::new(),
            int_table: OnceLock::new(),
            decode_table: OnceLock::new(),
            wide_decode: OnceLock::new(),
            wide_toks: Default::default(),
            auto_meta: AutoMeta {
                added_tokens: added_meta,
                post_processor_json,
                prepend_scheme: prepend_scheme_str,
                known_token_ids,
                single_word,
            },
        };
        tk.build_chunk_table();
        Ok(tk)
    }

    /// Compact AutoTokenizer metadata parsed during `Tokenizer::new` so Python
    /// avoids re-parsing the full tokenizer.json on construction.
    fn _auto_meta(&self) -> AutoMetaTuple {
        (
            self.auto_meta.added_tokens.clone(),
            self.auto_meta.post_processor_json.clone(),
            self.auto_meta.prepend_scheme.clone(),
            self.auto_meta.known_token_ids.clone(),
            self.auto_meta.single_word.clone(),
        )
    }

    /// Do the work of the first calls now, for example before a server starts to
    /// answer. Never needed for correct results.
    ///
    /// - `warmup()` starts the threads and builds the table of Python ints.
    /// - `warmup(texts)` also learns the words of typical texts (`str`, `bytes`,
    ///   or an iterable of them; a few MB are plenty), so that the first real
    ///   calls are as fast as later ones.
    ///
    /// Returns the number of learned entries.
    #[pyo3(signature = (texts = None, num_threads = 0))]
    fn warmup(
        &self,
        py: Python<'_>,
        texts: Option<&Bound<'_, PyAny>>,
        num_threads: usize,
    ) -> PyResult<usize> {
        let _ = self.ints(py);
        if num_threads > 1 {
            let _ = fixed_pool(num_threads);
        }
        if let Some(obj) = texts {
            let items: Vec<TextArg> = if obj.is_instance_of::<pyo3::types::PyString>()
                || obj.is_instance_of::<pyo3::types::PyBytes>()
                || obj.is_instance_of::<pyo3::types::PyByteArray>()
            {
                vec![obj.extract()?]
            } else {
                obj.extract()?
            };
            if !items.is_empty() {
                let stream_wide = self.stream_wide_ok(None);
                let wide = if stream_wide {
                    WideCopies::default()
                } else {
                    wide_args(py, &items, num_threads)?
                };
                let res = py.detach(|| {
                    self.encode_batch_sep_t::<u32>(&items, &wide, stream_wide, num_threads, false, None)
                });
                if let Err(err) = res {
                    return Err(match err {
                        Ok(b) => bad_input_to_pyerr(py, &items, b),
                        Err(e) => e,
                    });
                }
            }
        }
        Ok(self.learned.len())
    }

    /// Most memory, in MiB, that this tokenizer may use to remember the words it
    /// has seen (default: 128). It starts at 512 KiB and grows as needed; all
    /// threads share it. Change it with `set_cache_limit_mb`.
    #[getter]
    fn cache_limit_mb(&self) -> usize {
        self.learned.limit_mib()
    }

    /// Set `cache_limit_mb`. 0 turns remembering off; a larger limit helps when
    /// a corpus has very many different words. Results are the same either way.
    fn set_cache_limit_mb(&self, mb: usize) {
        self.learned.set_limit_mib(mb);
        self.long_table.set_limit_mib(mb / 4);
        self.spill.set_limit((mb << 20) / 4);
    }

    /// Number of words remembered so far, those of the vocabulary included
    /// (approximate while other threads are encoding).
    #[getter]
    fn learned_entries(&self) -> usize {
        self.learned.len()
    }

    /// `repr(tok)` — show what it is.
    fn __repr__(&self) -> String {
        format!(
            "Tokenizer(n_vocab={}, path={:?})",
            self.vocab_size, self.source_path
        )
    }

    /// `len(tok)` -> vocab size.
    fn __len__(&self) -> usize {
        self.vocab_size
    }

    /// Pickle support: reconstruct from the tokenizer.json path. Enables sending
    /// a Tokenizer to multiprocessing workers / datasets.map(num_proc=...).
    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (String,))> {
        let cls: Py<PyAny> = py.get_type::<Tokenizer>().into_any().unbind();
        Ok((cls, (self.source_path.clone(),)))
    }

    /// Load the tokenizer of a Hugging Face repo (needs `huggingface_hub`).
    ///
    /// Reads `tokenizer.json`, or converts `tekken.json`, `tiktoken.model` or
    /// `vocab.json` + `merges.txt` if the repo has no such file. `warmup` may be
    /// True or sample texts, see `warmup()`.
    #[staticmethod]
    #[pyo3(signature = (repo_id, revision = None, warmup = None))]
    fn from_pretrained(
        py: Python<'_>,
        repo_id: &str,
        revision: Option<&str>,
        warmup: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let hub = py.import("huggingface_hub").map_err(|_| {
            PyValueError::new_err(
                "from_pretrained requires huggingface_hub (pip install huggingface_hub)",
            )
        })?;
        let kwargs = pyo3::types::PyDict::new(py);
        if let Some(rev) = revision {
            kwargs.set_item("revision", rev)?;
        }
        let path: String = match hub.call_method("hf_hub_download", (repo_id, "tokenizer.json"), Some(&kwargs)) {
            Ok(p) => p.extract()?,
            Err(orig_err) => {
                let fmt = py.import("tuetoken._formats")?;
                let res = fmt.call_method1("resolve_non_json_repo", (repo_id, revision))?;
                if res.is_none() {
                    return Err(orig_err);
                }
                res.extract()?
            }
        };
        let tk = Self::new(&path)?;
        tk.apply_warmup_arg(py, warmup)?;
        Ok(tk)
    }

    /// Load a Mistral `tekken.json`, from a local path or a Hugging Face repo.
    #[staticmethod]
    #[pyo3(signature = (source, revision = None, warmup = None))]
    fn from_tekken(
        py: Python<'_>,
        source: &str,
        revision: Option<&str>,
        warmup: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let fmt = py.import("tuetoken._formats")?;
        let res = fmt.call_method1("try_load_tekken_repo", (source, revision))?;
        if res.is_none() {
            return Err(PyValueError::new_err(format!("no tekken.json found for {source:?}")));
        }
        let (path, _cfg): (String, Py<PyAny>) = res.extract()?;
        let tk = Self::new(&path)?;
        tk.apply_warmup_arg(py, warmup)?;
        Ok(tk)
    }

    /// Load an OpenAI encoding by its name ("o200k_base", "cl100k_base", "gpt2",
    /// ...) or by the name of a model that uses it ("gpt-4o").
    ///
    /// The first call downloads OpenAI's file, checks its hash and keeps the
    /// result in `~/.cache/tuetoken`. The `tiktoken` package is not needed.
    #[staticmethod]
    #[pyo3(signature = (name, warmup = None))]
    fn from_tiktoken(py: Python<'_>, name: &str, warmup: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let helper = py.import("tuetoken._tiktoken")?;
        let path: String = helper
            .call_method1("get_cached_tokenizer_path", (name,))?
            .extract()?;
        let tk = Self::new(&path)?;
        tk.apply_warmup_arg(py, warmup)?;
        Ok(tk)
    }

    /// The token ids of a text. Special tokens in it are read as plain
    /// characters.
    fn encode_ordinary<'py>(&self, py: Python<'py>, text: Text<'_>) -> Bound<'py, PyList> {
        let text: &str = &text;
        if text.len() < Self::DETACH_MIN {
            return self.with_scratch(|s| {
                s.out.clear();
                self.encode_into(text, Merge::Auto, true, s);
                self.to_pylist(py, &s.out)
            });
        }
        let ids = py.detach(|| self.encode_alone(text, false));
        let list = self.to_pylist(py, &ids);
        // Recycle `ids` allocation back into thread-local scratch so repeated
        // single-prompt calls (4KB–128KB) avoid per-call Vec malloc/free.
        if text.len() >= SPLIT_MIN {
            spare::keep(ids);
        } else if ids.capacity() <= (1 << 20) {
            let _ = SCRATCH.try_with(|cell| {
                if let Ok(mut s) = cell.try_borrow_mut() {
                    if ids.capacity() > s.out.capacity() {
                        s.out = ids;
                    }
                }
            });
        }
        list
    }

    /// Like `encode_ordinary` but WITHOUT the SentencePiece metaspace prepend —
    /// used by the AutoTokenizer wrapper for fragments after a special token under
    /// `prepend_scheme="first"`. Identical to `encode_ordinary` for non-metaspace
    /// models.
    fn encode_ordinary_no_prefix<'py>(&self, py: Python<'py>, text: Text<'_>) -> Bound<'py, PyList> {
        let text: &str = &text;
        if text.len() < Self::DETACH_MIN {
            return self.with_scratch(|s| {
                s.out.clear();
                self.encode_into(text, Merge::Auto, false, s);
                self.to_pylist(py, &s.out)
            });
        }
        let ids = py.detach(|| self.encode_one_p(text, Merge::Auto, false));
        self.to_pylist(py, &ids)
    }

    /// Register the AutoTokenizer's special tokens so `encode_special` can split on
    /// them in Rust. Parallel arrays `contents`/`ids`/`lstrip`/`rstrip`; `scheme` is
    /// the metaspace prepend rule for fragments (0 none, 1 always, 2 first).
    fn set_special_tokens(&mut self, contents: Vec<String>, ids: Vec<u32>,
                          lstrip: Vec<bool>, rstrip: Vec<bool>, scheme: u8) -> PyResult<()> {
        use aho_corasick::{AhoCorasick, MatchKind};
        self.special_prefilter = SpecialPrefilter::from_patterns(&contents);
        self.special_ac = if contents.is_empty() {
            None
        } else {
            Some(
                AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(&contents)
                    .map_err(|e| PyValueError::new_err(format!("special-token matcher: {e}")))?,
            )
        };
        self.special_max_len = contents.iter().map(|s| s.len()).max().unwrap_or(0);
        self.special_cut = contents.iter().any(|t| {
            let next = t.chars().skip(1);
            t.chars().zip(next).any(|(a, b)| matches!(b, ' ' | '"' | ',' | ':' | '、' | '。' | '！' | '，' | '？') || (a.is_ascii_digit() && b.is_ascii_alphabetic()))
        });
        self.special_ids = ids;
        self.special_lstrip = lstrip;
        self.special_rstrip = rstrip;
        self.prepend_scheme = scheme;
        Ok(())
    }

    /// More tokens that `skip_special_tokens` leaves out, besides those that the
    /// file marks as special. Before the first decode.
    fn _mark_special(&mut self, ids: Vec<u32>) {
        for id in ids {
            if let Some(special) = self.special_skip_mask.get_mut(id as usize) {
                *special = true;
            }
        }
        self.decode_table = OnceLock::new();
        self.wide_decode = OnceLock::new();
    }

    /// Configure Whisper-specific decode handling in Rust (timestamp token range
    /// starting at `ts_begin`, plus `<|startofprev|>` / `<|startoftranscript|>` ids
    /// for prompt stripping when `skip_special_tokens=True`).
    fn set_whisper_decode(&mut self, ts_begin: u32, sop_id: u32, sot_id: u32) {
        self.whisper_ts_begin = ts_begin;
        self.whisper_sop_id = sop_id;
        self.whisper_sot_id = sot_id;
    }

    /// Like `encode_ordinary`, but recognizes the special tokens registered with
    /// this tokenizer, without adding any (BOS, EOS).
    ///
    /// `AutoTokenizer` registers the ones of its model and uses this method; a
    /// `Tokenizer` on its own has none.
    fn encode_special<'py>(&self, py: Python<'py>, text: Text<'_>) -> Bound<'py, PyList> {
        if text.len() < Self::DETACH_MIN {
            return self.with_scratch(|s| {
                s.out.clear();
                self.encode_special_into(&text, s);
                self.to_pylist(py, &s.out)
            });
        }
        self.one_row(py, &text, RowFrame::default()).0
    }

    /// One row of `encode_special_post_masked`, for a text that is not in a
    /// list: its ids between `prefix` and `suffix`, and as many ones.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (text, prefix, suffix, budget = None, trunc_left = false, want_mask = true))]
    fn encode_special_row<'py>(
        &self,
        py: Python<'py>,
        text: &Bound<'py, PyAny>,
        prefix: &Bound<'py, PyList>,
        suffix: &Bound<'py, PyList>,
        budget: Option<usize>,
        trunc_left: bool,
        want_mask: bool,
    ) -> PyResult<(Bound<'py, PyList>, Option<Bound<'py, PyList>>)> {
        let ids = |list: &Bound<'py, PyList>| if list.is_empty() { Ok(Vec::new()) } else { list.extract::<Vec<u32>>() };
        let (prefix, suffix) = (ids(prefix)?, ids(suffix)?);
        self.one_row_of(py, text, RowFrame { prefix: &prefix, suffix: &suffix, budget, trunc_left, mask: want_mask, early: false })
    }

    /// `encode_special` for many texts, in parallel (`num_threads=0`: all cores).
    #[pyo3(signature = (texts, num_threads = 0))]
    fn encode_special_batch<'py>(&self, py: Python<'py>, texts: &Bound<'py, PyAny>, num_threads: usize) -> PyResult<Bound<'py, PyList>> {
        let (seqs, _) = self.build_special_post_lists(py, texts, &[], &[], None, false, false, num_threads)?;
        Ok(seqs)
    }

    /// AutoTokenizer `__call__` fast path (single sequences, no tensors): special
    /// -aware encode of every text in parallel, then build each row's Python list
    /// directly as `prefix + content + suffix` (content truncated to `budget`,
    /// from the left if `trunc_left`) from the pre-built int table — no Python
    /// per-row list surgery.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (texts, prefix, suffix, budget = None, trunc_left = false, num_threads = 0))]
    fn encode_special_post<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        prefix: Vec<u32>,
        suffix: Vec<u32>,
        budget: Option<usize>,
        trunc_left: bool,
        num_threads: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        let (seqs, _) = self.build_special_post_lists(
            py,
            texts,
            &prefix,
            &suffix,
            budget,
            trunc_left,
            false,
            num_threads,
        )?;
        Ok(seqs)
    }

    /// Same as `encode_special_post`, optionally also constructing the all-1s
    /// `attention_mask` Python lists in the same Rust FFI pass (avoiding a
    /// Python `[[1] * len(q) for q in seqs]` loop over 10K+ rows).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (texts, prefix, suffix, budget = None, trunc_left = false, want_mask = true, num_threads = 0))]
    fn encode_special_post_masked<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        prefix: Vec<u32>,
        suffix: Vec<u32>,
        budget: Option<usize>,
        trunc_left: bool,
        want_mask: bool,
        num_threads: usize,
    ) -> PyResult<(Bound<'py, PyList>, Option<Bound<'py, PyList>>)> {
        self.build_special_post_lists(
            py,
            texts,
            &prefix,
            &suffix,
            budget,
            trunc_left,
            want_mask,
            num_threads,
        )
    }

    /// `encode_ordinary` as raw memory instead of a list: `bytes` of native
    /// `uint32`, for `numpy.frombuffer(out, dtype=numpy.uint32)`. Saves making a
    /// Python int per token. `decode_array` is the way back.
    fn encode_to_bytes<'py>(&self, py: Python<'py>, text: Text<'_>) -> Bound<'py, PyBytes> {
        let text: &str = &text;
        let toks = py.detach(|| self.encode_alone(text, false));
        // SAFETY: reinterpret &[u32] as &[u8]; u32 has no padding/invalid bytes
        // and the slice is 4*len bytes, all initialized. Native-endian, matching
        // numpy.frombuffer on the same machine.
        let bytes =
            unsafe { std::slice::from_raw_parts(toks.as_ptr() as *const u8, toks.len() * 4) };
        PyBytes::new(py, bytes)
    }

    /// Force the streaming merger on every chunk — for parity testing only.
    fn _encode_ordinary_stream(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.detach(|| self.encode_one(text, Merge::Stream))
    }

    /// Force scan-and-merge on every chunk (never stream) — for parity testing
    /// only. Lets tests pit scan vs stream on identical long inputs, which the
    /// default path can't (it auto-streams chunks over the threshold).
    fn _encode_ordinary_scan(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.detach(|| self.encode_one(text, Merge::Scan))
    }

    /// `len(encode_ordinary(text))`, without building the list.
    fn count_tokens(&self, py: Python<'_>, text: Text<'_>) -> usize {
        let text: &str = &text;
        if text.len() < Self::DETACH_MIN {
            return self.count_ordinary_one(text);
        }
        py.detach(|| self.count_alone(text, false))
    }

    /// `len(encode_special(text))`, without building the list.
    fn count_special_tokens(&self, py: Python<'_>, text: Text<'_>) -> usize {
        let text: &str = &text;
        if text.len() < Self::DETACH_MIN {
            return self.count_special_one(text);
        }
        py.detach(|| self.count_alone(text, true))
    }

    /// `count_special_tokens` for many texts, in parallel.
    #[pyo3(signature = (texts, num_threads = 0))]
    fn count_special_tokens_batch(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        num_threads: usize,
    ) -> PyResult<Vec<usize>> {
        if let Some(batch) = try_extract_fast_batch(py, texts) {
            if !batch.has_bytes {
                let slice = &batch.items;
                let (total_len, work) = (batch.total_len, batch.work);
                if self.normalizer.is_ascii_identity() && self.items_pipe_ok() && self.whole_docs(&batch, num_threads, 1) {
                    let res = self.maybe_detach(py, work, || {
                        self.encode_fast_short_t::<u32, true>(slice, total_len, work, num_threads, false)
                    });
                    return match res {
                        Ok((_, counts)) => Ok(counts),
                        Err(b) => Err(bad_fast_to_pyerr(py, &batch, b)),
                    };
                }
                let res = self.maybe_detach(py, work, || {
                    self.count_fast_items(slice, work, num_threads, true)
                });
                return match res {
                    Ok(counts) => Ok(counts),
                    Err(b) => Err(bad_fast_to_pyerr(py, &batch, b)),
                };
            }
        }
        no_single_text(texts)?;
        let texts: Vec<PyText> = texts.extract()?;
        let wide = wide_texts(py, &texts, num_threads)?;
        let views = text_views(&texts, &wide);
        let total: usize = views.iter().map(|t| t.len()).sum();
        if num_threads == 1 || views.len() <= 1 || !parallel_ok() || total < 65_536 {
            return Ok(self.maybe_detach(py, total, || {
                views.iter().map(|t| self.count_special_one(t)).collect()
            }));
        }
        Ok(py.detach(|| {
            self.par_over(num_threads, &views, |t| t.len(), |t| self.count_special_one(t))
        }))
    }

    /// Encode a UTF-8 file in parallel, without reading it into Python first.
    ///
    /// With `separator` the file is split into documents on it. Returns the same
    /// dict of NumPy arrays as `encode_ordinary_to_buffer`.
    #[pyo3(signature = (path, num_threads = 0, separator = None, dtype = None))]
    fn encode_file_to_buffer<'py>(
        &self,
        py: Python<'py>,
        path: std::path::PathBuf,
        num_threads: usize,
        separator: Option<&Bound<'py, PyAny>>,
        dtype: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sep = extract_sep_arg(separator)?;
        let np_mod = || {
            py.import("numpy").map_err(|_| {
                PyValueError::new_err("encode_file_to_buffer requires numpy (pip install numpy)")
            })
        };
        let narrow = match &dtype {
            None => false,
            Some(d) => {
                let name: String = np_mod()?.call_method1("dtype", (d,))?.getattr("name")?.extract()?;
                match name.as_str() {
                    "uint32" => false,
                    "uint16" => {
                        if self.vocab_size > 1 << 16 {
                            return Err(PyValueError::new_err(format!(
                                "dtype uint16 needs a vocabulary of at most 65536 ids (this one has {})",
                                self.vocab_size
                            )));
                        }
                        true
                    }
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "dtype must be uint16 or uint32, not {other}"
                        )))
                    }
                }
            }
        };
        let (data, counts) = if narrow {
            let res = py.detach(|| -> Result<(Vec<u16>, Vec<usize>), FileEncodeErr> {
                let fb = FileBytes::open(&path).map_err(FileEncodeErr::Io)?;
                self.encode_raw_bytes_sep_t::<u16>(fb.as_slice(), num_threads, true, sep.as_deref())
                    .map_err(FileEncodeErr::Encode)
            });
            let (d, c) = res.map_err(file_err_to_pyerr)?;
            (TokenBuffer::new_u16(d), c)
        } else {
            let res = py.detach(|| -> Result<(Vec<u32>, Vec<usize>), FileEncodeErr> {
                let fb = FileBytes::open(&path).map_err(FileEncodeErr::Io)?;
                self.encode_raw_bytes_sep_t::<u32>(fb.as_slice(), num_threads, true, sep.as_deref())
                    .map_err(FileEncodeErr::Encode)
            });
            let (d, c) = res.map_err(file_err_to_pyerr)?;
            (TokenBuffer::new(d), c)
        };
        flat_dict(py, "encode_file_to_buffer", data, &counts)
    }

    /// Count the tokens of a UTF-8 file: one int, or with `separator` a list with
    /// the count of every document.
    #[pyo3(signature = (path, num_threads = 0, separator = None))]
    fn count_tokens_file(
        &self,
        py: Python<'_>,
        path: std::path::PathBuf,
        num_threads: usize,
        separator: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let sep = extract_sep_arg(separator)?;
        let has_sep = sep.is_some();
        let res = py.detach(|| -> Result<Vec<usize>, FileEncodeErr> {
            let fb = FileBytes::open(&path).map_err(FileEncodeErr::Io)?;
            self.encode_raw_bytes_sep_t::<u32>(fb.as_slice(), num_threads, false, sep.as_deref())
                .map(|(_, c)| c)
                .map_err(FileEncodeErr::Encode)
        });
        let counts = res.map_err(file_err_to_pyerr)?;
        if has_sep {
            Ok(counts.into_pyobject(py)?.into_any().unbind())
        } else {
            let total: usize = counts.into_iter().sum();
            Ok(total.into_pyobject(py)?.into_any().unbind())
        }
    }

    /// Cut a text to at most `max_tokens` tokens and return what is left of it.
    ///
    /// `side` says where to cut: "right" keeps the beginning, "left" the end. Only
    /// about as much text as is kept gets encoded, however long the rest is.
    /// `special=True` recognizes registered special tokens (`encode_special`).
    #[pyo3(signature = (text, max_tokens, side = "right", special = false))]
    fn truncate<'py>(
        &self,
        py: Python<'py>,
        text: &Bound<'py, PyString>,
        max_tokens: usize,
        side: &str,
        special: bool,
    ) -> PyResult<Bound<'py, PyString>> {
        let right = match side {
            "right" => true,
            "left" => false,
            other => {
                return Err(PyValueError::new_err(format!(
                    "side must be 'right' or 'left', not {other:?}"
                )))
            }
        };
        if max_tokens == 0 {
            return Ok(PyString::new(py, ""));
        }
        if right && max_tokens < 2048 && self.normalizer.is_identity() {
            let special = special && self.special_ac.is_some();
            if let Some(head) = self.head_text(text.as_any().as_borrowed(), max_tokens + 1, special) {
                let kept = self.with_scratch(|sc| {
                    sc.out.clear();
                    if special {
                        self.encode_special_prefix_into(&head, max_tokens + 1, sc);
                    } else {
                        self.encode_ordinary_prefix_into(&head, max_tokens + 1, sc);
                    }
                    let ids = sc.out.get(..max_tokens).filter(|_| sc.out.len() > max_tokens)?;
                    Some(self.decode_slice_to_pystr(py, ids, false, false, 0.02, 1500, &mut sc.utf8))
                });
                if let Some(kept) = kept {
                    return Ok(kept);
                }
            }
        }
        let utf8: Text = text.as_any().as_borrowed().extract()?;
        let txt: &str = &utf8;
        if txt.is_empty() {
            return Ok(text.clone());
        }
        // O(max_tokens) early-exit fast path for BOTH right and left truncation:
        // never scans or encodes the discarded portion of multi-MB documents!
        if Self::early_worthy((max_tokens, !right), txt.len()) {
            let need = max_tokens.saturating_add(1);
            let run_into = |sc: &mut Scratch| {
                sc.out.clear();
                if right {
                    if special && self.special_ac.is_some() {
                        self.encode_special_prefix_into(txt, need, sc);
                    } else {
                        self.encode_ordinary_prefix_into(txt, need, sc);
                    }
                } else if special && self.special_ac.is_some() {
                    self.encode_special_suffix_into(txt, need, sc);
                } else {
                    self.encode_ordinary_suffix_into(txt, need, sc);
                }
            };
            if max_tokens < 2048 && self.normalizer.is_identity() {
                return Ok(self.with_scratch(|sc| {
                    run_into(sc);
                    if sc.out.len() <= max_tokens {
                        return text.clone();
                    }
                    let sub = if right {
                        &sc.out[..max_tokens]
                    } else {
                        &sc.out[sc.out.len() - max_tokens..]
                    };
                    self.decode_slice_to_pystr(py, sub, false, false, 0.02, 1500, &mut sc.utf8)
                }));
            }
            let ids: Vec<u32> = py.detach(|| {
                self.with_scratch(|sc| {
                    run_into(sc);
                    sc.out.clone()
                })
            });
            if ids.len() <= max_tokens {
                return Ok(text.clone());
            }
            let sub = if right {
                &ids[..max_tokens]
            } else {
                &ids[ids.len() - max_tokens..]
            };
            return Ok(self.with_scratch(|sc| {
                self.decode_slice_to_pystr(py, sub, false, false, 0.02, 1500, &mut sc.utf8)
            }));
        }
        if txt.len() < Self::DETACH_MIN {
            return Ok(self.with_scratch(|sc| {
                sc.out.clear();
                if special && self.special_ac.is_some() {
                    self.encode_special_into(txt, sc);
                } else {
                    self.encode_into(txt, Merge::Auto, true, sc);
                }
                if sc.out.len() <= max_tokens {
                    return text.clone();
                }
                let sub = if right {
                    &sc.out[..max_tokens]
                } else {
                    &sc.out[sc.out.len() - max_tokens..]
                };
                self.decode_slice_to_pystr(py, sub, false, false, 0.02, 1500, &mut sc.utf8)
            }));
        }
        let ids: Vec<u32> = py.detach(|| self.encode_alone(txt, special));
        if ids.len() <= max_tokens {
            return Ok(text.clone());
        }
        let sub = if right {
            &ids[..max_tokens]
        } else {
            &ids[ids.len() - max_tokens..]
        };
        Ok(self.with_scratch(|sc| {
            self.decode_slice_to_pystr(py, sub, false, false, 0.02, 1500, &mut sc.utf8)
        }))
    }

    /// Split a text into pieces of at most `max_tokens` tokens, for example for
    /// retrieval. Neighbouring pieces share `overlap` tokens. `special=True`
    /// recognizes registered special tokens (`encode_special`).
    #[pyo3(signature = (text, max_tokens, overlap = 0, special = false))]
    fn chunk_text<'py>(
        &self,
        py: Python<'py>,
        text: &Bound<'py, PyString>,
        max_tokens: usize,
        overlap: usize,
        special: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        if max_tokens == 0 {
            return Err(PyValueError::new_err("max_tokens must be > 0"));
        }
        if overlap >= max_tokens {
            return Err(PyValueError::new_err("overlap must be < max_tokens"));
        }
        let utf8: Text = text.as_any().as_borrowed().extract()?;
        let txt: &str = &utf8;
        if txt.is_empty() {
            return Ok(PyList::empty(py));
        }
        let single_list = || -> Bound<'py, PyList> {
            unsafe {
                let list = pyo3::ffi::PyList_New(1);
                assert!(!list.is_null(), "list alloc");
                pyo3::ffi::PyList_SET_ITEM(list, 0, text.clone().into_ptr());
                Bound::from_owned_ptr(py, list).cast_into_unchecked()
            }
        };
        if txt.len() < Self::DETACH_MIN {
            return Ok(self.with_scratch(|sc| {
                sc.out.clear();
                if special && self.special_ac.is_some() {
                    self.encode_special_into(txt, sc);
                } else {
                    self.encode_into(txt, Merge::Auto, true, sc);
                }
                let n = sc.out.len();
                if n <= max_tokens {
                    return single_list();
                }
                let step = max_tokens - overlap;
                let nchunks = (n - overlap).div_ceil(step);
                unsafe {
                    let list = pyo3::ffi::PyList_New(nchunks as pyo3::ffi::Py_ssize_t);
                    assert!(!list.is_null(), "list alloc");
                    let mut pos = 0usize;
                    for idx in 0..nchunks {
                        let end = (pos + max_tokens).min(n);
                        let piece = self.decode_slice_to_pystr(
                            py,
                            &sc.out[pos..end],
                            false,
                            false,
                            0.02,
                            1500,
                            &mut sc.utf8,
                        );
                        pyo3::ffi::PyList_SET_ITEM(list, idx as pyo3::ffi::Py_ssize_t, piece.into_ptr());
                        pos += step;
                    }
                    Bound::from_owned_ptr(py, list).cast_into_unchecked()
                }
            }));
        }
        let ids: Vec<u32> = py.detach(|| self.encode_alone(txt, special));
        let n = ids.len();
        if n <= max_tokens {
            return Ok(single_list());
        }
        let step = max_tokens - overlap;
        let nchunks = (n - overlap).div_ceil(step);
        Ok(self.with_scratch(|sc| unsafe {
            let list = pyo3::ffi::PyList_New(nchunks as pyo3::ffi::Py_ssize_t);
            assert!(!list.is_null(), "list alloc");
            let mut pos = 0usize;
            for idx in 0..nchunks {
                let end = (pos + max_tokens).min(n);
                let piece = self.decode_slice_to_pystr(
                    py,
                    &ids[pos..end],
                    false,
                    false,
                    0.02,
                    1500,
                    &mut sc.utf8,
                );
                pyo3::ffi::PyList_SET_ITEM(list, idx as pyo3::ffi::Py_ssize_t, piece.into_ptr());
                pos += step;
            }
            Bound::from_owned_ptr(py, list).cast_into_unchecked()
        }))
    }

    /// Encode, and say where each token is in the text: `(ids, offsets)`.
    ///
    /// An offset is `(start, end)` in bytes of the UTF-8 text. SentencePiece
    /// models (Llama 2, Mistral 7B, Gemma) change the text before they split it,
    /// so they raise a ValueError here.
    fn encode_with_offsets<'py>(
        &self,
        py: Python<'py>,
        text: Text<'_>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let text: &str = &text;
        if !self.is_byte_level || self.singleton_eow.is_some() {
            return Err(PyValueError::new_err(
                "encode_with_offsets is only available for plain ByteLevel models \
                 (byte_fallback/SentencePiece or end_of_word_suffix models transform \
                 the text, so offsets wouldn't map to the original)",
            ));
        }
        // A normalizer rewrites the text (e.g. NFC composes decomposed chars),
        // which shifts byte positions — offsets into the original would be wrong.
        // Already-normalized input returns `Cow::Borrowed` (zero O(n) memcmp!).
        if !self.normalizer.is_identity()
            && matches!(self.normalize(text), std::borrow::Cow::Owned(ref o) if o.as_str() != text)
        {
            return Err(PyValueError::new_err(
                "encode_with_offsets: input is not already normalized and this \
                 model applies a normalizer; byte offsets into the \
                 original text are undefined (normalize the text first)",
            ));
        }
        if self.fast_pretok == FastPretok::Pipe
            && !self.pretok_pipe.as_ref().is_some_and(|p| p.is_slice_only())
        {
            return Err(PyValueError::new_err(
                "encode_with_offsets: this model's pre_tokenizer mutates piece bytes \
                 (e.g. add_prefix_space or post-ByteLevel splitting); raw input byte \
                 offsets are undefined",
            ));
        }
        // Fast path (100% of real ByteLevel models, including non-monotonic models
        // like Qwen3.6-35B, Llama-4, gpt-oss-20b!): encode via our full SIMD +
        // SharedTable + parallel engine, then reconstruct exact contiguous byte
        // spans from `byte_span[t].1` with adjacent `PyLong` sharing!
        if self.byte_len_exact {
            if text.len() < Self::DETACH_MIN {
                return self.with_scratch(|s| {
                    s.out.clear();
                    self.encode_into(text, Merge::Auto, true, s);
                    self.build_offsets_pytuple(py, &s.out)
                });
            }
            let ids = py.detach(|| self.encode_alone(text, false));
            return self.build_offsets_pytuple(py, &ids);
        }
        // Fallback for synthetic ByteLevel vocabs missing some byte singletons:
        // uses the batch span-merger (`merge_with_spans`), which requires monotonic merges.
        if !self.monotonic {
            return Err(PyValueError::new_err(
                "encode_with_offsets: this model's merge table is non-monotonic \
                 and requires the canonical merger, which the offset path does \
                 not implement; offsets would not match encode() (encode/decode \
                 are unaffected)",
            ));
        }
        let bytes = text.as_bytes();
        let (ids, spans) = py.detach(|| {
            let mut ids = Vec::new();
            let mut spans = Vec::new();
            let (mut toks, mut sp, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
            match self.fast_pretok {
                FastPretok::Cjk => {
                    let (mut cur, mut nxt) = (Vec::new(), Vec::new());
                    cjk::chunk_ranges(text, &mut cur, &mut nxt);
                    for &(ps, pe) in &cur {
                        self.emit_chunk_offsets(
                            bytes, ps, pe, &mut ids, &mut spans, &mut toks, &mut sp, &mut pairs,
                        );
                    }
                }
                FastPretok::BlockScan => {
                    let n = bytes.len();
                    let mut pos = 0usize;
                    while pos < n {
                        let end = pretok::next_chunk_end(self.kind, bytes, pos);
                        self.emit_chunk_offsets(
                            bytes, pos, end, &mut ids, &mut spans, &mut toks, &mut sp, &mut pairs,
                        );
                        pos = end;
                    }
                }
                FastPretok::Pipe => {
                    let pipe = self.pretok_pipe.as_ref().expect("Pipe mode has pretok_pipe");
                    for (ps, pe) in pipe.chunk_ranges(text) {
                        self.emit_chunk_offsets(
                            bytes, ps, pe, &mut ids, &mut spans, &mut toks, &mut sp, &mut pairs,
                        );
                    }
                }
                FastPretok::WholeText => {
                    self.emit_chunk_offsets(
                        bytes, 0, bytes.len(), &mut ids, &mut spans, &mut toks, &mut sp, &mut pairs,
                    );
                }
            }
            (ids, spans)
        });
        let ids_list = self.to_pylist(py, &ids);
        let spans_py = spans.into_pyobject(py)?;
        PyTuple::new(py, [ids_list.into_any(), spans_py.into_any()])
    }

    /// `encode_with_offsets` as NumPy arrays, much faster for long texts:
    /// `{"input_ids": uint32 [n], "offsets": int64 [n, 2]}`.
    fn encode_with_offsets_buffer<'py>(
        &self,
        py: Python<'py>,
        text: Text<'_>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let text: &str = &text;
        if !self.is_byte_level || self.singleton_eow.is_some() {
            return Err(PyValueError::new_err(
                "encode_with_offsets_buffer is only available for plain ByteLevel models \
                 (byte_fallback/SentencePiece or end_of_word_suffix models transform \
                 the text, so offsets wouldn't map to the original)",
            ));
        }
        if !self.normalizer.is_identity()
            && matches!(self.normalize(text), std::borrow::Cow::Owned(ref o) if o.as_str() != text)
        {
            return Err(PyValueError::new_err(
                "encode_with_offsets_buffer: input is not already normalized and this \
                 model applies a normalizer; byte offsets into the \
                 original text are undefined (normalize the text first)",
            ));
        }
        if self.fast_pretok == FastPretok::Pipe
            && !self.pretok_pipe.as_ref().is_some_and(|p| p.is_slice_only())
        {
            return Err(PyValueError::new_err(
                "encode_with_offsets_buffer: this model's pre_tokenizer mutates piece bytes \
                 (e.g. add_prefix_space or post-ByteLevel splitting); raw input byte \
                 offsets are undefined",
            ));
        }
        let who = "encode_with_offsets_buffer";
        ndarray(py, who)?;
        let (ids, offs_flat): (Vec<u32>, Vec<i64>) = if self.byte_len_exact {
            let build = |ids: Vec<u32>| -> (Vec<u32>, Vec<i64>) {
                let n = ids.len();
                let mut offs: Vec<i64> = Vec::with_capacity(n * 2);
                let span_tbl = self.byte_span.as_slice();
                let tbl_len = span_tbl.len();
                if n >= 500_000 && parallel_ok() {
                    let nt = rayon::current_num_threads().clamp(2, 32);
                    let clen = n.div_ceil(nt);
                    // Pass 1: parallel chunk byte-length totals (zero writes).
                    let sums: Vec<i64> = ids
                        .par_chunks(clen)
                        .map(|ch| {
                            let mut acc = 0i64;
                            for &tid in ch {
                                let iu = tid as usize;
                                if iu < tbl_len {
                                    // SAFETY: `iu < tbl_len`.
                                    acc += unsafe { span_tbl.get_unchecked(iu).1 as i64 };
                                }
                            }
                            acc
                        })
                        .collect();
                    let mut base = Vec::with_capacity(sums.len());
                    let mut acc = 0i64;
                    for s in sums {
                        base.push(acc);
                        acc += s;
                    }
                    // Pass 2: parallel disjoint fill (parallelizes both LUT reads & page faults!).
                    let dst_uninit = &mut offs.spare_capacity_mut()[..n * 2];
                    dst_uninit
                        .par_chunks_mut(clen * 2)
                        .zip(ids.par_chunks(clen))
                        .zip(base.par_iter())
                        .for_each(|((out_ch, id_ch), &start_pos)| {
                            let mut pos = start_pos;
                            let p = out_ch.as_mut_ptr() as *mut i64;
                            for (i, &tid) in id_ch.iter().enumerate() {
                                let iu = tid as usize;
                                let len = if iu < tbl_len {
                                    // SAFETY: `iu < tbl_len`.
                                    unsafe { span_tbl.get_unchecked(iu).1 as i64 }
                                } else {
                                    0
                                };
                                // SAFETY: `out_ch` has length `2 * id_ch.len()`.
                                unsafe {
                                    *p.add(i * 2) = pos;
                                    pos += len;
                                    *p.add(i * 2 + 1) = pos;
                                }
                            }
                        });
                    // SAFETY: Pass 2 initialized all `2 * n` elements.
                    unsafe { offs.set_len(n * 2) };
                } else {
                    let mut pos = 0i64;
                    // SAFETY: `offs` has capacity `2 * n`; we initialize every slot `[0..2*n]`.
                    unsafe {
                        let dst = offs.as_mut_ptr();
                        for (i, &tid) in ids.iter().enumerate() {
                            let iu = tid as usize;
                            let len = if iu < tbl_len { (*span_tbl.as_ptr().add(iu)).1 as i64 } else { 0 };
                            *dst.add(i * 2) = pos;
                            pos += len;
                            *dst.add(i * 2 + 1) = pos;
                        }
                        offs.set_len(n * 2);
                    }
                }
                (ids, offs)
            };
            self.maybe_detach(py, text.len(), || {
                let ids = self.encode_alone(text, false);
                build(ids)
            })
        } else {
            if !self.monotonic {
                return Err(PyValueError::new_err(
                    "encode_with_offsets_buffer: this model's merge table is non-monotonic \
                     and requires the canonical merger",
                ));
            }
            let bytes = text.as_bytes();
            py.detach(|| {
                let mut ids = Vec::new();
                let mut spans = Vec::new();
                let (mut toks, mut sp, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
                match self.fast_pretok {
                    FastPretok::Cjk => {
                        let (mut cur, mut nxt) = (Vec::new(), Vec::new());
                        cjk::chunk_ranges(text, &mut cur, &mut nxt);
                        for &(ps, pe) in &cur {
                            self.emit_chunk_offsets(
                                bytes, ps, pe, &mut ids, &mut spans, &mut toks, &mut sp, &mut pairs,
                            );
                        }
                    }
                    FastPretok::BlockScan => {
                        let n = bytes.len();
                        let mut pos = 0usize;
                        while pos < n {
                            let end = pretok::next_chunk_end(self.kind, bytes, pos);
                            self.emit_chunk_offsets(
                                bytes, pos, end, &mut ids, &mut spans, &mut toks, &mut sp, &mut pairs,
                            );
                            pos = end;
                        }
                    }
                    FastPretok::Pipe => {
                        let pipe = self.pretok_pipe.as_ref().expect("Pipe mode has pretok_pipe");
                        for (ps, pe) in pipe.chunk_ranges(text) {
                            self.emit_chunk_offsets(
                                bytes, ps, pe, &mut ids, &mut spans, &mut toks, &mut sp, &mut pairs,
                            );
                        }
                    }
                    FastPretok::WholeText => {
                        self.emit_chunk_offsets(
                            bytes, 0, bytes.len(), &mut ids, &mut spans, &mut toks, &mut sp, &mut pairs,
                        );
                    }
                }
                let mut offs = Vec::with_capacity(spans.len() * 2);
                for (a, b) in spans {
                    offs.push(a as i64);
                    offs.push(b as i64);
                }
                (ids, offs)
            })
        };
        let n = ids.len();
        let d = PyDict::new(py);
        d.set_item("input_ids", np_array(py, who, TokenBuffer::new(ids), &[n])?)?;
        d.set_item("offsets", np_array(py, who, TokenBuffer::new_i64(offs_flat), &[n, 2])?)?;
        Ok(d)
    }

    /// `encode_ordinary` for many texts (`str` or UTF-8 `bytes`), in parallel:
    /// one list of ids for each. `num_threads=0` uses all cores.
    ///
    /// For a whole corpus, `encode_ordinary_to_buffer` is faster still: it
    /// returns one array instead of a Python int per token.
    #[pyo3(signature = (texts, num_threads = 0))]
    fn encode_ordinary_batch<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        num_threads: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        if let Some(item) = only_str(texts) {
            let text: Text = item.extract()?;
            if num_threads == 0 || text.len() < SPLIT_MIN {
                return PyList::new(py, [self.encode_ordinary(py, text)]);
            }
        }
        if let Some(batch) = try_extract_fast_batch(py, texts) {
            if self.whole_docs(&batch, num_threads, 1) {
                let slice = &batch.items;
                let (total_len, work) = (batch.total_len, batch.work);
                if self.normalizer.is_ascii_identity() && self.items_pipe_ok() {
                    #[cfg(not(any(PyPy, GraalPy)))]
                    if let Some(res) = self.encode_fast_short_lists::<false>(py, &batch, num_threads, RowFrame::default()) {
                        return res.map(|(l, _)| l).map_err(|b| bad_fast_to_pyerr(py, &batch, b));
                    }
                    let res = py.detach(|| self.encode_fast_short_t::<u32, false>(slice, total_len, work, num_threads, true));
                    let (data, counts) = match res {
                        Ok(v) => v,
                        Err(b) => return Err(bad_fast_to_pyerr(py, &batch, b)),
                    };
                    drop(batch);
                    let lists = self.data_to_pylists(py, &data, &counts, num_threads);
                    spare::keep(data);
                    return Ok(lists);
                }
                let res = self.maybe_detach(py, work, || {
                    self.encode_fast_items_flat_cap(slice, work, num_threads, false, None)
                });
                let chunks = match res {
                    Ok(c) => c,
                    Err(b) => return Err(bad_fast_to_pyerr(py, &batch, b)),
                };
                drop(batch);
                return Ok(self.chunks_to_pylists(py, &chunks, num_threads));
            }
        }
        no_single_text(texts)?;
        let texts: Vec<TextArg> = texts.extract()?;
        let stream_wide = self.stream_wide_ok(None);
        let wide = if stream_wide { WideCopies::default() } else { wide_args(py, &texts, num_threads)? };
        let res = py.detach(|| self.encode_batch_sep_t::<u32>(&texts, &wide, stream_wide, num_threads, true, None));
        let (data, counts) = match res {
            Ok(v) => v,
            Err(Ok(b)) => return Err(bad_input_to_pyerr(py, &texts, b)),
            Err(Err(e)) => return Err(e),
        };
        Ok(self.data_to_pylists(py, &data, &counts, num_threads))
    }


    /// `count_tokens` for many texts (`str` or UTF-8 `bytes`), in parallel.
    ///
    /// With `separator` (`bytes`) every text is first split into documents on it,
    /// as `text.split(separator)` would, and each document gets its own count.
    #[pyo3(signature = (texts, num_threads = 0, separator = None))]
    fn count_tokens_batch(&self, py: Python<'_>, texts: &Bound<'_, PyAny>, num_threads: usize, separator: Option<Vec<u8>>) -> PyResult<Vec<usize>> {
        if separator.is_none() {
            if let Some(batch) = try_extract_fast_batch(py, texts) {
                if self.whole_docs(&batch, num_threads, 1) {
                    let slice = &batch.items;
                    let (total_len, work) = (batch.total_len, batch.work);
                    if self.normalizer.is_ascii_identity() && self.items_pipe_ok() {
                        let res = py.detach(|| self.encode_fast_short_t::<u32, false>(slice, total_len, work, num_threads, false));
                        return match res {
                            Ok((_, counts)) => Ok(counts),
                            Err(b) => Err(bad_fast_to_pyerr(py, &batch, b)),
                        };
                    }
                    let res = self.maybe_detach(py, work, || {
                        self.count_fast_items(slice, work, num_threads, false)
                    });
                    return match res {
                        Ok(counts) => Ok(counts),
                        Err(b) => Err(bad_fast_to_pyerr(py, &batch, b)),
                    };
                }
            }
        }
        no_single_text(texts)?;
        let texts: Vec<TextArg> = texts.extract()?;
        let stream_wide = self.stream_wide_ok(separator.as_deref());
        let wide = if stream_wide { WideCopies::default() } else { wide_args(py, &texts, num_threads)? };
        let res = py.detach(|| self.encode_batch_sep_t::<u32>(&texts, &wide, stream_wide, num_threads, false, separator.as_deref()));
        match res {
            Ok((_, counts)) => Ok(counts),
            Err(Ok(b)) => Err(bad_input_to_pyerr(py, &texts, b)),
            Err(Err(e)) => Err(e),
        }
    }

    /// Encode texts into one padded batch of NumPy arrays, for training.
    ///
    /// Rows are `max_length` ids wide: longer texts are cut, shorter ones filled
    /// up with `pad_id`. Without `max_length` the longest text sets the width.
    /// Returns `{"input_ids": uint32 [rows, width], "attention_mask": uint8}`,
    /// with 1 in the mask for tokens and 0 for padding.
    #[pyo3(signature = (texts, max_length = None, pad_id = 0, num_threads = 0))]
    fn encode_batch<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        max_length: Option<usize>,
        pad_id: u32,
        num_threads: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        // One row of both matrices.
        let put_row = |seq: &[u32], irow: &mut [std::mem::MaybeUninit<u32>], mrow: &mut [std::mem::MaybeUninit<u8>]| {
            let (len, width) = (seq.len().min(irow.len()), irow.len());
            // SAFETY: both rows have `width` elements
            unsafe {
                std::ptr::copy_nonoverlapping(seq.as_ptr(), irow.as_mut_ptr() as *mut u32, len);
                std::ptr::write_bytes(mrow.as_mut_ptr() as *mut u8, 1u8, len);
                std::ptr::write_bytes((mrow.as_mut_ptr() as *mut u8).add(len), 0u8, width - len);
            }
            for x in &mut irow[len..] {
                x.write(pad_id);
            }
        };
        // Zero-copy views over owned TokenBuffers (eliminates PyBytes + .copy() double-copy).
        let to_dict = |ids: Vec<u32>, mask: Vec<u8>, rows: usize, width: usize| -> PyResult<Bound<'py, PyDict>> {
            let matrix = |buf| np_array(py, "encode_batch", buf, &[rows, width]);
            let out = PyDict::new(py);
            out.set_item("input_ids", matrix(TokenBuffer::new(ids))?)?;
            out.set_item("attention_mask", matrix(TokenBuffer::new_u8(mask))?)?;
            Ok(out)
        };
        let fast_chunks: Option<Vec<(Vec<u32>, Vec<usize>)>> =
            if let Some(batch) = try_extract_fast_batch(py, texts) {
                if !batch.has_bytes {
                    let early_exit_worthy = max_length
                        .is_some_and(|ml| batch.max_len > ml.saturating_mul(6).saturating_add(128));
                    let slice = &batch.items;
                    let (total_len, work) = (batch.total_len, batch.work);
                    if let Some(width) = max_length.filter(|&ml| early_exit_worthy && ml > 0 && slice.len() > 1) {
                        // the threads write the rows into the matrices as they
                        // encode them
                        let rows = slice.len();
                        let res = py.detach(|| {
                            let mut ids: Vec<u32> = spare::vec(rows * width).0;
                            let mut mask: Vec<u8> = spare::vec(rows * width).0;
                            let (to_ids, to_mask) = (Slots(ids.as_mut_ptr()), Slots(mask.as_mut_ptr()));
                            self.encode_rows_cap(slice, num_threads, false, (width, false), |r, c| {
                                // SAFETY: row `r` is inside the capacity, and
                                // nobody else has it
                                unsafe {
                                    put_row(
                                        c,
                                        std::slice::from_raw_parts_mut(to_ids.at(r * width) as *mut std::mem::MaybeUninit<u32>, width),
                                        std::slice::from_raw_parts_mut(to_mask.at(r * width) as *mut std::mem::MaybeUninit<u8>, width),
                                    );
                                }
                            })?;
                            // SAFETY: every row was written
                            unsafe {
                                ids.set_len(rows * width);
                                mask.set_len(rows * width);
                            }
                            Ok((ids, mask))
                        });
                        return match res {
                            Ok((ids, mask)) => to_dict(ids, mask, rows, width),
                            Err(b) => Err(bad_fast_to_pyerr(py, &batch, b)),
                        };
                    }
                    if self.normalizer.is_ascii_identity()
                        && self.items_pipe_ok()
                        && self.whole_docs(&batch, num_threads, 8)
                        && !early_exit_worthy
                    {
                        let res = self.maybe_detach(py, work, || {
                            self.encode_fast_short_t::<u32, false>(slice, total_len, work, num_threads, true)
                        });
                        match res {
                            Ok((data, counts)) => {
                                drop(batch);
                                Some(vec![(data, row_ends(counts))])
                            }
                            Err(b) => return Err(bad_fast_to_pyerr(py, &batch, b)),
                        }
                    } else if max_length.is_some() || batch.max_len < SPLIT_MIN {
                        let trunc_cap = max_length.map(|ml| (ml, false));
                        let detach_work = max_length.map_or(work, |ml| work.min(Self::read_limit((ml, false)).saturating_mul(4 * slice.len())));
                        let res = self.maybe_detach(py, detach_work, || {
                            self.encode_fast_items_flat_cap(slice, work, num_threads, false, trunc_cap)
                        });
                        match res {
                            Ok(c) => {
                                drop(batch);
                                Some(c)
                            }
                            Err(b) => return Err(bad_fast_to_pyerr(py, &batch, b)),
                        }
                    } else if self.stream_wide_ok(None) {
                        // long documents are cut into tasks
                        drop(batch);
                        no_single_text(texts)?;
                        let texts: Vec<TextArg> = texts.extract()?;
                        let res = py.detach(|| self.encode_batch_sep_t::<u32>(&texts, &WideCopies::default(), true, num_threads, true, None));
                        match res {
                            Ok((data, counts)) => Some(vec![(data, row_ends(counts))]),
                            Err(Ok(b)) => return Err(bad_input_to_pyerr(py, &texts, b)),
                            Err(Err(e)) => return Err(e),
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

        let chunks: Vec<(Vec<u32>, Vec<usize>)> = if let Some(c) = fast_chunks {
            c
        } else {
            no_single_text(texts)?;
            let texts: Vec<PyText> = texts.extract()?;
            let wide = wide_texts(py, &texts, num_threads)?;
            let seqs: Vec<Vec<u32>> = py.detach(|| {
                if let Some(ml) = max_length {
                    self.par_texts(num_threads, &texts, &wide, |t| {
                        self.with_scratch(|sc| {
                            sc.out.clear();
                            self.encode_ordinary_prefix_into(t, ml, sc);
                            sc.out.clone()
                        })
                    })
                } else {
                    self.par_texts(num_threads, &texts, &wide, |t| self.encode_one(t, Merge::Auto))
                }
            });
            let total: usize = seqs.iter().map(|s| s.len()).sum();
            let mut flat = Vec::with_capacity(total);
            let mut ends = Vec::with_capacity(seqs.len());
            for s in seqs {
                flat.extend_from_slice(&s);
                ends.push(flat.len());
            }
            vec![(flat, ends)]
        };

        let row_slices = chunk_rows(&chunks);
        let rows = row_slices.len();
        let width = max_length.unwrap_or_else(|| row_slices.iter().map(|s| s.len()).max().unwrap_or(0));
        let (ids_flat, mask_flat) = py.detach(|| {
            let total = rows * width;
            let mut ids_flat: Vec<u32> = spare::vec(total).0;
            let mut mask_flat: Vec<u8> = spare::vec(total).0;
            if width > 0 {
                self.fill_rows(num_threads, rows, width, &mut ids_flat, &mut mask_flat, |r, i, m| put_row(row_slices[r], i, m));
                // SAFETY: put_row wrote every element
                unsafe {
                    ids_flat.set_len(total);
                    mask_flat.set_len(total);
                }
            }
            (ids_flat, mask_flat)
        });
        drop(row_slices);
        chunks.into_iter().for_each(|(ids, _)| spare::keep(ids));

        to_dict(ids_flat, mask_flat, rows, width)
    }

    /// Encode texts (`str` or UTF-8 `bytes`) into one flat NumPy array, in
    /// parallel. The fastest way through a whole corpus: no Python object is made
    /// per token, and NumPy gets the array without a copy.
    ///
    /// Returns `{"data": ids, "offsets": int64 [documents + 1]}`; the ids of
    /// document `i` are `data[offsets[i]:offsets[i + 1]]`. Ids are `uint32`, or
    /// with `dtype="uint16"` half as large, for vocabularies of up to 65,536 ids.
    /// With `separator` (`bytes`) every text is first split into documents on it,
    /// as `text.split(separator)` would.
    #[pyo3(signature = (texts, num_threads = 0, separator = None, dtype = None))]
    fn encode_ordinary_to_buffer<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        num_threads: usize,
        separator: Option<Vec<u8>>,
        dtype: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        // dtype: None / "uint32" (default) or "uint16" (any spelling numpy
        // accepts, e.g. np.uint16): half the output memory, for vocabularies of
        // at most 65,536 ids.
        let np_mod = || py.import("numpy").map_err(|_| PyValueError::new_err("encode_ordinary_to_buffer requires numpy (pip install numpy)"));
        let narrow = match &dtype {
            None => false,
            Some(d) => {
                let name: String = np_mod()?.call_method1("dtype", (d,))?.getattr("name")?.extract()?;
                match name.as_str() {
                    "uint32" => false,
                    "uint16" => {
                        if self.vocab_size > 1 << 16 {
                            return Err(PyValueError::new_err(format!(
                                "dtype uint16 needs a vocabulary of at most 65536 ids (this one has {})",
                                self.vocab_size
                            )));
                        }
                        true
                    }
                    other => return Err(PyValueError::new_err(format!("dtype must be uint16 or uint32, not {other}"))),
                }
            }
        };
        let (data, counts) = if narrow {
            self.encode_to_token_buffer::<u16>(py, texts, num_threads, separator.as_deref(), TokenBuffer::new_u16)?
        } else {
            self.encode_to_token_buffer::<u32>(py, texts, num_threads, separator.as_deref(), TokenBuffer::new)?
        };
        flat_dict(py, "encode_ordinary_to_buffer", data, &counts)
    }

    /// All-Rust padded batch for AutoTokenizer.__call__(return_tensors=...): special
    /// -aware encode (parallel), splice the post-processor's `prefix`/`suffix`
    /// special ids around each row, truncate the CONTENT to fit `max_length`
    /// (reserving the specials), pad to a rectangular `[rows, width]`, and build the
    /// attention mask — handed to numpy as int64 with no Python per-row work. Single
    /// -sequence post-processors only (pairs stay on the Python path).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (texts, prefix, suffix, max_length = None, pad_id = 0,
                        truncation = false, pad_to_max = false, pad_left = false,
                        trunc_left = false, num_threads = 0))]
    fn encode_special_padded<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        prefix: Vec<i64>,
        suffix: Vec<i64>,
        max_length: Option<usize>,
        pad_id: i64,
        truncation: bool,
        pad_to_max: bool,
        pad_left: bool,
        trunc_left: bool,
        num_threads: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n_special = prefix.len() + suffix.len();
        let trunc_cap = if truncation {
            max_length.map(|ml| (ml.saturating_sub(n_special), trunc_left))
        } else {
            None
        };
        // One row of both matrices from its content (cut to `width`).
        let put_row = |c: &[u32], irow: &mut [std::mem::MaybeUninit<i64>], mrow: &mut [std::mem::MaybeUninit<i64>]| {
            let width = irow.len();
            // clamp content so prefix+content+suffix never overruns the row.
            let cl = trunc_cap.map_or(c.len(), |(cap, _)| c.len().min(cap)).min(width.saturating_sub(n_special));
            let cslice: &[u32] = if trunc_left && cl < c.len() { &c[c.len() - cl..] } else { &c[..cl] };
            let used = (n_special + cl).min(width);
            let off = if pad_left { width - used } else { 0 };
            // Contiguous per-array fills so LLVM auto-vectorizes pad/mask/u32->i64.
            for x in &mut irow[..off] { x.write(pad_id); }
            for x in &mut mrow[..off] { x.write(0); }
            let mut w = off;
            let plen = prefix.len().min(width - w);
            for (dst, &v) in irow[w..w + plen].iter_mut().zip(&prefix[..plen]) {
                dst.write(v);
            }
            w += plen;
            let clen = cslice.len().min(width - w);
            for (dst, &v) in irow[w..w + clen].iter_mut().zip(&cslice[..clen]) {
                dst.write(v as i64);
            }
            w += clen;
            let slen = suffix.len().min(width - w);
            for (dst, &v) in irow[w..w + slen].iter_mut().zip(&suffix[..slen]) {
                dst.write(v);
            }
            w += slen;
            for x in &mut mrow[off..w] { x.write(1); }
            for x in &mut irow[w..width] { x.write(pad_id); }
            for x in &mut mrow[w..width] { x.write(0); }
        };
        // zero-copy: numpy views the Rust-filled buffers (kept alive via .base)
        let to_dict = |ids: Vec<i64>, mask: Vec<i64>, rows: usize, width: usize| -> PyResult<Bound<'py, PyDict>> {
            let out = PyDict::new(py);
            let matrix = |m| np_array(py, "return_tensors", TokenBuffer::new_i64(m), &[rows, width]);
            out.set_item("input_ids", matrix(ids)?)?;
            out.set_item("attention_mask", matrix(mask)?)?;
            Ok(out)
        };
        // One short text needs nothing of what follows.
        if let Some(item) = only_str(texts) {
            let text: Text = item.extract()?;
            let cap = trunc_cap.filter(|&c| Self::early_worthy(c, text.len()));
            if cap.map_or(text.len(), |c| text.len().min(Self::read_limit(c))) < Self::DETACH_MIN {
                let (ids, mask, width) = self.with_scratch(|s| {
                    self.encode_special_cap(&text, cap, s);
                    let kept = trunc_cap.map_or(s.out.len(), |(c, _)| c.min(s.out.len()));
                    let width = if pad_to_max { max_length.unwrap_or(0) } else { n_special + kept };
                    let (mut ids, mut mask) = (Vec::with_capacity(width), Vec::with_capacity(width));
                    put_row(&s.out, &mut ids.spare_capacity_mut()[..width], &mut mask.spare_capacity_mut()[..width]);
                    // SAFETY: `put_row` wrote the whole row
                    unsafe {
                        ids.set_len(width);
                        mask.set_len(width);
                    }
                    (ids, mask, width)
                });
                return to_dict(ids, mask, 1, width);
            }
        }
        // Universal FastBatch path: extract list/tuple of str ONCE (zero PyIter_Next,
        // zero Vec<PyText>, zero double-extract on truncation batches).
        let batch = try_extract_fast_batch(py, texts);
        if let Some(batch) = batch.as_ref().filter(|b| !b.has_bytes) {
            let early_exit_worthy = trunc_cap.is_some_and(|c| Self::early_worthy(c, batch.max_len));
            let slice = &batch.items;
            if let Some(cap) = trunc_cap.filter(|&(cap, _)| early_exit_worthy && cap > 0 && slice.len() > 1) {
                // Some document is so long that it will very likely fill
                // its row: with the width known, the threads write the
                // rows into the matrices as they encode them.
                let (rows, width) = (slice.len(), n_special + cap.0);
                let res = py.detach(|| {
                    let mut ids: Vec<i64> = spare::vec(rows * width).0;
                    let mut mask: Vec<i64> = spare::vec(rows * width).0;
                    let longest = std::sync::atomic::AtomicUsize::new(0);
                    let (to_ids, to_mask) = (Slots(ids.as_mut_ptr()), Slots(mask.as_mut_ptr()));
                    self.encode_rows_cap(slice, num_threads, true, cap, |r, c| {
                        // SAFETY: row `r` is inside the capacity, and
                        // nobody else has it
                        let row = |m: &Slots<i64>| unsafe { std::slice::from_raw_parts_mut(m.at(r * width) as *mut std::mem::MaybeUninit<i64>, width) };
                        put_row(c, row(&to_ids), row(&to_mask));
                        longest.fetch_max(c.len(), std::sync::atomic::Ordering::Relaxed);
                    })?;
                    // no row is full after all: move them together
                    let used = if pad_to_max { width } else { n_special + longest.into_inner() };
                    if used < width {
                        let from = if pad_left { width - used } else { 0 };
                        for m in [&to_ids, &to_mask] {
                            for r in 0..rows {
                                // SAFETY: inside the matrix; a row never
                                // moves past the start of the next one
                                unsafe { std::ptr::copy(m.at(r * width + from), m.at(r * used), used) };
                            }
                        }
                    }
                    // SAFETY: every row was written
                    unsafe {
                        ids.set_len(rows * used);
                        mask.set_len(rows * used);
                    }
                    Ok((ids, mask, used))
                });
                return match res {
                    Ok((ids, mask, width)) => to_dict(ids, mask, rows, width),
                    Err(b) => Err(bad_fast_to_pyerr(py, batch, b)),
                };
            }
        }
        let chunks = self.capped_chunks(py, texts, batch, trunc_cap, num_threads)?;

        let row_slices = chunk_rows(&chunks);
        let rows = row_slices.len();
        // content length per row after truncation (reserving the specials).
        let trunc_cap = if truncation {
            max_length.map(|ml| ml.saturating_sub(n_special))
        } else {
            None
        };
        let content_len = |c: &[u32]| trunc_cap.map_or(c.len(), |cap| c.len().min(cap));
        let width = if pad_to_max {
            max_length.unwrap_or(0)
        } else {
            row_slices.iter().map(|c| n_special + content_len(c)).max().unwrap_or(0)
        };

        // Fill both [rows, width] int64 matrices in parallel, one row per task,
        // writing every element exactly once (no up-front zero fill).
        let (ids, mask) = py.detach(|| {
            let total = rows * width;
            let mut ids: Vec<i64> = spare::vec(total).0;
            let mut mask: Vec<i64> = spare::vec(total).0;
            if width > 0 {
                self.fill_rows(num_threads, rows, width, &mut ids, &mut mask, |r, i, m| put_row(row_slices[r], i, m));
                // SAFETY: put_row wrote all `width` elements of every row.
                unsafe {
                    ids.set_len(total);
                    mask.set_len(total);
                }
            }
            (ids, mask)
        });
        drop(row_slices);
        chunks.into_iter().for_each(|(ids, _)| spare::keep(ids));

        to_dict(ids, mask, rows, width)
    }

    /// Rows of one or two texts each, as a post-processor makes them: the ids
    /// `parts[0]`, the first text, `parts[1]`, the second one, `parts[2]`; `kinds`
    /// are the type ids of all of them in this order, one for each text. With
    /// `budget` the two texts keep so many tokens together: only the longer one is
    /// cut (at its start if `trunc_left`), unless both have more than half of
    /// them; then each keeps half, and the longer one the odd token, as in Hugging
    /// Face's tokenizers. `pad` is `(id, width, left)`: fill rows up to `width`,
    /// or if that is 0 to the longest one. Returns
    /// ids, attention mask and type ids (the latter two if wanted) as lists, or
    /// as int64 arrays with `matrix`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (firsts, seconds, parts, kinds, budget = None, trunc_left = false, pad = None, want_mask = true, want_kinds = false, matrix = false, num_threads = 0))]
    fn encode_special_rows<'py>(
        &self,
        py: Python<'py>,
        firsts: &Bound<'py, PyAny>,
        seconds: Option<&Bound<'py, PyAny>>,
        parts: (Vec<u32>, Vec<u32>, Vec<u32>),
        kinds: Vec<u32>,
        budget: Option<usize>,
        trunc_left: bool,
        pad: Option<(u32, usize, bool)>,
        want_mask: bool,
        want_kinds: bool,
        matrix: bool,
        num_threads: usize,
    ) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>, Option<Bound<'py, PyAny>>)> {
        // of either text no more than all the budget can stay
        let cap = budget.map(|b| (b, trunc_left));
        let content = |t| self.capped_chunks(py, t, try_extract_fast_batch(py, t), cap, num_threads);
        let (a, b) = (content(firsts)?, seconds.map(content).transpose()?);
        let first = chunk_rows(&a);
        let second = b.as_ref().map_or(vec![&[][..]; first.len()], |b| chunk_rows(b));
        if first.len() != second.len() || kinds.len() != parts.0.len() + parts.1.len() + parts.2.len() + 2 {
            return Err(PyValueError::new_err("as many first as second texts, and a type id for every part"));
        }
        let mut rows = PairRows { first, second, parts: [&parts.0, &parts.1, &parts.2], kinds: &kinds, pad: (0, 0, false) };
        if let Some(most) = budget {
            let mut first_longer: Vec<bool> = rows.first.iter().zip(&rows.second).map(|(a, b)| a.len() > b.len()).collect();
            if most % 2 == 1 {
                // which one gets the odd token? Of long texts only the start or end was encoded: count them
                let long = |r: &usize| rows.first[*r].len() >= most && rows.second[*r].len() >= most;
                let open: Vec<usize> = (0..first_longer.len()).filter(long).collect();
                if let (false, Some(seconds)) = (open.is_empty(), seconds) {
                    let count = |texts: &Bound<'py, PyAny>| {
                        let some = open.iter().map(|&r| texts.get_item(r)).collect::<PyResult<Vec<_>>>()?;
                        self.count_special_tokens_batch(py, PyList::new(py, some)?.as_any(), num_threads)
                    };
                    for ((&r, x), y) in open.iter().zip(count(firsts)?).zip(count(seconds)?) {
                        first_longer[r] = x > y;
                    }
                }
            }
            let keep = |t: &[u32], n: usize| if trunc_left { t.len() - n..t.len() } else { 0..n };
            for ((a, b), longer) in rows.first.iter_mut().zip(&mut rows.second).zip(first_longer) {
                let (x, y) = (a.len(), b.len());
                if x + y > most {
                    let (small, large) = (most / 2, most - most / 2);
                    let (half_a, half_b) = if longer { (large, small) } else { (small, large) };
                    *a = &a[keep(a, x.min(most.saturating_sub(y).max(half_a)))];
                    *b = &b[keep(b, y.min(most.saturating_sub(x).max(half_b)))];
                }
            }
        }
        let n = rows.first.len();
        if let Some((id, width, left)) = pad {
            let longest = || (0..n).map(|r| rows.len(r)).max().unwrap_or(0);
            rows.pad = (if width == 0 { longest() } else { width }, id, left);
        }
        let lens: Vec<usize> = (0..n).map(|r| rows.len(r).max(rows.pad.0)).collect();
        if matrix {
            let width = lens.first().copied().unwrap_or(0);
            if lens.iter().any(|&l| l != width) {
                return Err(PyValueError::new_err("rows of different lengths make no array: use padding and truncation"));
            }
            let (ids, mask, kinds) = py.detach(|| (rows.ids::<i64>(), want_mask.then(|| rows.mask::<i64>()), want_kinds.then(|| rows.type_ids::<i64>())));
            let array = |m| np_array(py, "return_tensors", TokenBuffer::new_i64(m), &[n, width]);
            return Ok((array(ids)?, mask.map(array).transpose()?, kinds.map(array).transpose()?));
        }
        let lists = |m: Vec<u32>| {
            let l = self.data_to_pylists(py, &m, &lens, num_threads).into_any();
            spare::keep(m);
            l
        };
        Ok((lists(rows.ids()), want_mask.then(|| lists(rows.mask())), want_kinds.then(|| lists(rows.type_ids()))))
    }

    /// `[table[i] for i in ids]` for a list of plain ints; `None` if `ids` is
    /// something else or an id is not in the table.
    #[staticmethod]
    #[pyo3(name = "_take")]
    fn take<'py>(py: Python<'py>, table: &Bound<'py, PyList>, ids: &Bound<'py, PyList>) -> Option<Bound<'py, PyList>> {
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
        // SAFETY: the GIL is held, and no Python code runs between the checks of
        // the ids (code of their classes may run before) and the end; each slot
        // of the new list gets one owned reference
        unsafe {
            use pyo3::ffi;
            let n = ids.len();
            let list = Bound::from_owned_ptr_or_opt(py, ffi::PyList_New(n as ffi::Py_ssize_t))?;
            // (which may have collected garbage)
            if ids.len() != n {
                return None;
            }
            Self::with_buffers(|s| {
                s.out.clear();
                s.out.reserve(n);
                if !extract_pylist_u32_into(ids.as_ptr(), n, s.out.as_mut_ptr(), pylong_inline_ok(py)) {
                    ffi::PyErr_Clear();
                    return None;
                }
                s.out.set_len(n);
                if s.out.iter().any(|&t| t as usize >= table.len()) {
                    return None;
                }
                let item = |k: usize| ffi::PyList_GET_ITEM(table.as_ptr(), s.out[k] as ffi::Py_ssize_t);
                for k in 0..n {
                    if k + 8 < n {
                        chunk_table::prefetch_write(item(k + 8) as *const u8);
                    }
                    let o = item(k);
                    ffi::Py_INCREF(o);
                    ffi::PyList_SET_ITEM(list.as_ptr(), k as ffi::Py_ssize_t, o);
                }
                Some(list.cast_into_unchecked())
            })
        }
        #[cfg(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))]
        {
            let ids: Vec<usize> = ids.extract().ok()?;
            let items: Option<Vec<_>> = ids.into_iter().map(|i| table.get_item(i).ok()).collect();
            PyList::new(py, items?).ok()
        }
    }

    /// `decode` for many sequences, in parallel: a list of lists of ids, or a
    /// two-dimensional integer array or CPU tensor. Same options as `decode`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (sequences, num_threads = 0, skip_special_tokens = false, decode_with_timestamps = false, time_precision = 0.02, segment_size = 1500))]
    fn decode_batch<'py>(
        &self,
        py: Python<'py>,
        sequences: &Bound<'py, PyAny>,
        num_threads: usize,
        skip_special_tokens: bool,
        decode_with_timestamps: bool,
        time_precision: f64,
        segment_size: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        // Fast extraction into one flat Vec<u32> + row ends:
        // 1. 2D C-contiguous integer buffer (numpy ndarray, torch CPU tensor):
        //    zero Python int boxing!
        // 2. Plain list[list[int]]: direct inline PyLong digit reads + prefetch.
        // 3. Fallback: generic PyO3 Vec<Vec<u32>> extraction.
        const PAR_DECODE_MIN_TOKS: usize = 1 << 14;
        let sequences = &tuple_as_list(sequences);
        if let Ok(rows) = sequences.cast_exact::<PyList>() {
            // Only a look: to count references would write to every row, and the
            // threads that read the rows next would have to fetch them from here.
            // SAFETY: the index is in range; no Python code runs
            let is_tuple = |r: usize| unsafe {
                pyo3::ffi::PyTuple_CheckExact(pyo3::ffi::PyList_GET_ITEM(rows.as_ptr(), r as pyo3::ffi::Py_ssize_t)) != 0
            };
            if (0..rows.len()).any(is_tuple) {
                let rows = PyList::new(py, rows.iter().map(|r| tuple_as_list(&r)))?;
                return self.decode_batch(py, &rows, num_threads, skip_special_tokens, decode_with_timestamps, time_precision, segment_size);
            }
        }
        let inline_long = pylong_inline_ok(py);
        let (flat_ids, row_ends): (Vec<u32>, Vec<usize>) = unsafe {
            let ptr = sequences.as_ptr();
            if pyo3::ffi::PyList_Check(ptr) != 0 {
                let nrows = pyo3::ffi::PyList_GET_SIZE(ptr) as usize;
                let mut total_est = 0usize;
                let mut all_lists = true;
                for r in 0..nrows {
                    let row = pyo3::ffi::PyList_GET_ITEM(ptr, r as pyo3::ffi::Py_ssize_t);
                    if pyo3::ffi::PyList_Check(row) == 0 {
                        all_lists = false;
                        break;
                    }
                    total_est += pyo3::ffi::PyList_GET_SIZE(row) as usize;
                }
                #[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
                if all_lists && inline_long && !(decode_with_timestamps && self.whisper_ts_begin != u32::MAX) && self.wide_ok() {
                    // (short strings are made by the calling thread in any case, which
                    // is most of the work: not worth waking others for a few)
                    let few = if total_est < 32 * nrows { 2 * PAR_DECODE_MIN_TOKS } else { PAR_DECODE_MIN_TOKS };
                    let nt = if total_est < few || nrows <= 1 { 1 } else { num_threads };
                    if let Some(out) = self.decode_lists(py, ptr, nrows, nt, skip_special_tokens) {
                        return Ok(out);
                    }
                }
                if all_lists {
                    let mut flat: Vec<u32> = Vec::with_capacity(total_est);
                    let ends = row_ends((0..nrows).map(|r| pyo3::ffi::PyList_GET_SIZE(pyo3::ffi::PyList_GET_ITEM(ptr, r as pyo3::ffi::Py_ssize_t)) as usize).collect());
                    let dst = flat.as_mut_ptr();
                    let start = |r: usize| if r == 0 { 0 } else { ends[r - 1] };
                    // The items of a row may be objects whose class has code that
                    // changes the lists: is this still the row that was counted?
                    let read = |r: usize| {
                        if pyo3::ffi::PyList_GET_SIZE(ptr) as usize != nrows {
                            return false;
                        }
                        let row = Bound::from_borrowed_ptr(py, pyo3::ffi::PyList_GET_ITEM(ptr, r as pyo3::ffi::Py_ssize_t));
                        let (row, n) = (row.as_ptr(), ends[r] - start(r));
                        pyo3::ffi::PyList_Check(row) != 0
                            && pyo3::ffi::PyList_GET_SIZE(row) as usize == n
                            && extract_pylist_u32_into(row, n, dst.add(start(r)), inline_long)
                    };
                    #[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
                    let par_ex = inline_long && num_threads != 1 && nrows > 1 && total_est >= PAR_DECODE_MIN_TOKS && parallel_ok();
                    #[cfg(not(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
                    let par_ex = false;
                    #[allow(unused_mut)]
                    let mut done = Vec::new();
                    if par_ex {
                        #[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
                        {
                            // This thread holds the GIL throughout and runs no
                            // Python code, so nothing can change the lists or
                            // ints: workers read them directly (no C-API calls).
                            let (lp, dp) = (ptr as usize, dst as usize);
                            let idx: Vec<usize> = (0..nrows).collect();
                            done = self.par_over(num_threads, &idx, |&r| (ends[r] - start(r)) * 4, |&r| {
                                let row = pyo3::ffi::PyList_GET_ITEM(lp as *mut pyo3::ffi::PyObject, r as pyo3::ffi::Py_ssize_t);
                                extract_pylist_u32_inline_only(row, ends[r] - start(r), (dp as *mut u32).add(start(r)))
                            });
                        }
                    }
                    // the others, and rows with other items (big ints, bools, ...)
                    if (0..nrows).all(|r| done.get(r) == Some(&true) || read(r)) && pyo3::ffi::PyErr_Occurred().is_null() {
                        flat.set_len(total_est);
                        (flat, ends)
                    } else {
                        pyo3::ffi::PyErr_Clear();
                        let vecs = sequences.extract::<Vec<Vec<u32>>>()?;
                        let total: usize = vecs.iter().map(|v| v.len()).sum();
                        let mut flat = Vec::with_capacity(total);
                        let mut ends = Vec::with_capacity(vecs.len());
                        for v in vecs {
                            flat.extend_from_slice(&v);
                            ends.push(flat.len());
                        }
                        (flat, ends)
                    }
                } else {
                    // a list of arrays: read where they are
                    let arrays = IntRows::of(py, ptr);
                    let mut read: Option<(Vec<u32>, Vec<usize>)> = None;
                    if let Some(rows) = arrays.as_ref().map(|a| a.rows.as_slice()) {
                        let total: usize = rows.iter().map(|r| r.1).sum();
                        // (false if an id is out of range)
                        let nrows = rows.len();
                        let get = |r: usize, buf: &mut Vec<u32>| copy_int_buf_to_u32(rows[r].0 as *const u8, rows[r].1, rows[r].2, buf);
                        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
                        if !(decode_with_timestamps && self.whisper_ts_begin != u32::MAX) {
                            let nt = if total < PAR_DECODE_MIN_TOKS || nrows <= 1 || !parallel_ok() { 1 } else { num_threads };
                            if let Some(out) = self.decode_rows(py, nrows, nt, skip_special_tokens, |r| rows[r].1, get, |_| None) {
                                return Ok(out);
                            }
                        }
                        let (mut flat, mut ends, mut row) = (Vec::with_capacity(total), Vec::with_capacity(nrows), Vec::new());
                        let ok = (0..nrows).all(|r| {
                            let ok = get(r, &mut row);
                            flat.extend_from_slice(&row);
                            ends.push(flat.len());
                            ok
                        });
                        read = ok.then_some((flat, ends));
                    }
                    if let Some(res) = read {
                        res
                    } else {
                        let vecs = sequences.extract::<Vec<Vec<u32>>>()?;
                        let total: usize = vecs.iter().map(|v| v.len()).sum();
                        let mut flat = Vec::with_capacity(total);
                        let mut ends = Vec::with_capacity(vecs.len());
                        for v in vecs {
                            flat.extend_from_slice(&v);
                            ends.push(flat.len());
                        }
                        (flat, ends)
                    }
                }
            } else if pyo3::ffi::PyObject_CheckBuffer(ptr) != 0 {
                let mut guard = PyBufGuard {
                    view: std::mem::zeroed(),
                    active: false,
                };
                let flags = pyo3::ffi::PyBUF_ND | pyo3::ffi::PyBUF_STRIDES | pyo3::ffi::PyBUF_FORMAT;
                let mut got: Option<(Vec<u32>, Vec<usize>)> = None;
                if pyo3::ffi::PyObject_GetBuffer(ptr, &mut guard.view, flags) == 0 {
                    guard.active = true;
                    if guard.view.ndim == 2
                        && pyo3::ffi::PyBuffer_IsContiguous(&guard.view, b'C' as std::os::raw::c_char) != 0
                        && !guard.view.shape.is_null()
                    {
                        if let Some(kind) = classify_int_buffer(&guard.view) {
                            let nrows = *guard.view.shape as usize;
                            let ncols = *guard.view.shape.add(1) as usize;
                            let total = nrows.saturating_mul(ncols);
                            #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
                            if !(decode_with_timestamps && self.whisper_ts_begin != u32::MAX) {
                                let nt = if total < PAR_DECODE_MIN_TOKS || nrows <= 1 || !parallel_ok() { 1 } else { num_threads };
                                let (at, width) = (guard.view.buf as usize, ncols * guard.view.itemsize as usize);
                                let read = |r: usize, buf: &mut Vec<u32>| copy_int_buf_to_u32((at + r * width) as *const u8, ncols, kind, buf);
                                if let Some(out) = self.decode_rows(py, nrows, nt, skip_special_tokens, |_| ncols, read, |_| None) {
                                    return Ok(out);
                                }
                            }
                            let mut flat = Vec::new();
                            if copy_int_buf_to_u32(guard.view.buf as *const u8, total, kind, &mut flat) {
                                let mut ends = Vec::with_capacity(nrows);
                                for r in 1..=nrows {
                                    ends.push(r * ncols);
                                }
                                got = Some((flat, ends));
                            }
                        }
                    }
                } else {
                    pyo3::ffi::PyErr_Clear();
                }
                drop(guard);
                if let Some(res) = got {
                    res
                } else {
                    let vecs = sequences.extract::<Vec<Vec<u32>>>()?;
                    let total: usize = vecs.iter().map(|v| v.len()).sum();
                    let mut flat = Vec::with_capacity(total);
                    let mut ends = Vec::with_capacity(vecs.len());
                    for v in vecs {
                        flat.extend_from_slice(&v);
                        ends.push(flat.len());
                    }
                    (flat, ends)
                }
            } else {
                let vecs = sequences.extract::<Vec<Vec<u32>>>()?;
                let total: usize = vecs.iter().map(|v| v.len()).sum();
                let mut flat = Vec::with_capacity(total);
                let mut ends = Vec::with_capacity(vecs.len());
                for v in vecs {
                    flat.extend_from_slice(&v);
                    ends.push(flat.len());
                }
                (flat, ends)
            }
        };

        let nrows = row_ends.len();
        if num_threads == 1 || nrows <= 1 || !parallel_ok() || flat_ids.len() < PAR_DECODE_MIN_TOKS
        {
            let mut buf = Vec::with_capacity(256);
            unsafe {
                let outer = pyo3::ffi::PyList_New(nrows as pyo3::ffi::Py_ssize_t);
                assert!(!outer.is_null(), "list alloc");
                let mut start = 0usize;
                for (r, &end) in row_ends.iter().enumerate() {
                    let s = self.decode_slice_to_pystr(
                        py,
                        &flat_ids[start..end],
                        skip_special_tokens,
                        decode_with_timestamps,
                        time_precision,
                        segment_size,
                        &mut buf,
                    );
                    start = end;
                    pyo3::ffi::PyList_SET_ITEM(outer, r as pyo3::ffi::Py_ssize_t, s.into_ptr());
                }
                return Ok(Bound::from_owned_ptr(py, outer).cast_into_unchecked());
            }
        }

        // Tables built once before fanning out across rayon.
        let _ = self.decode_table();
        let wide = !(decode_with_timestamps && self.whisper_ts_begin != u32::MAX) && self.wide_ok();
        let ranges: Vec<(usize, usize)> = {
            let mut v = Vec::with_capacity(nrows);
            let mut start = 0usize;
            for &end in &row_ends {
                v.push((start, end));
                start = end;
            }
            v
        };
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
        if let Some(raw) = raw_obj::current(py).filter(|_| wide) {
            let ids = |r: usize| {
                let (a, b): (usize, usize) = ranges[r];
                &flat_ids[a..b]
            };
            if let Some(out) = self.texts_of_rows(py, raw, ranges.len(), num_threads, skip_special_tokens, |r| ids(r).len() * 4, |r, _| Some(Some(ids(r))), |_| None) {
                return Ok(out);
            }
        }
        if wide {
            let _ = self.wide_decode();
        }
        // 1. each row's plan (parallel): chars and kind from the per-token
        //    tables, or its gathered UTF-8 checked and measured
        let plans: Vec<RowPlan> = py.detach(|| {
            self.par_over(num_threads, &ranges, |&(a, b)| (b - a) * 4, |&(a, b)| {
                self.plan_row(&flat_ids[a..b], wide, skip_special_tokens, decode_with_timestamps, time_precision, segment_size)
            })
        });
        // 2. every `str` allocated at its final size and kind (GIL held)
        let mut objs: Vec<usize> = Vec::with_capacity(nrows);
        let mut datas: Vec<usize> = Vec::with_capacity(nrows);
        for p in &plans {
            let (o, d) = unsafe { Self::alloc_plan(py, p) };
            if o.is_null() {
                for &x in &objs {
                    unsafe { pyo3::ffi::Py_DECREF(x as *mut pyo3::ffi::PyObject) };
                }
                return Err(PyErr::fetch(py));
            }
            objs.push(o as usize);
            datas.push(d as usize);
        }
        // 3. text written into them (parallel; the strings are private until
        //    the list below is returned)
        let idx: Vec<usize> = (0..nrows).filter(|&i| datas[i] != 0).collect();
        py.detach(|| {
            self.par_over(num_threads, &idx, |&i| (ranges[i].1 - ranges[i].0) * 4, |&i| unsafe {
                let (a, b) = ranges[i];
                self.fill_plan(&plans[i], &flat_ids[a..b], skip_special_tokens, datas[i] as *mut u8);
            })
        });
        unsafe {
            let outer = pyo3::ffi::PyList_New(nrows as pyo3::ffi::Py_ssize_t);
            assert!(!outer.is_null(), "list alloc");
            for (r, &o) in objs.iter().enumerate() {
                pyo3::ffi::PyList_SET_ITEM(outer, r as pyo3::ffi::Py_ssize_t, o as *mut pyo3::ffi::PyObject);
            }
            Ok(Bound::from_owned_ptr(py, outer).cast_into_unchecked())
        }
    }

    /// The text of token ids: a list, a one-dimensional integer array or a CPU
    /// tensor.
    ///
    /// Ids that the vocabulary does not have are left out, and bytes that are not
    /// valid UTF-8 (half a character) become U+FFFD. `skip_special_tokens` leaves
    /// out the special tokens registered by `AutoTokenizer`. The other options
    /// are for Whisper models: write timestamp tokens as `<|1.20|>`.
    #[pyo3(signature = (tokens, skip_special_tokens = false, decode_with_timestamps = false, time_precision = 0.02, segment_size = 1500))]
    fn decode<'py>(
        &self,
        py: Python<'py>,
        tokens: &Bound<'py, PyAny>,
        skip_special_tokens: bool,
        decode_with_timestamps: bool,
        time_precision: f64,
        segment_size: usize,
    ) -> PyResult<Bound<'py, PyString>> {
        // Fast paths:
        // 1. Plain Python `list[int]`: direct inline PyLong digit read into a
        //    stack buffer (for `<= 2048` tokens, zero heap Vec<u32> alloc!) or
        //    single-alloc Vec<u32>, then direct PyUnicode_New for pure ASCII.
        // 2. 1D C-contiguous integer buffer (numpy ndarray, torch CPU tensor,
        //    array.array): zero Python int unboxing!
        // 3. Fallback: generic PyO3 Vec<u32> extraction.
        let tokens = &tuple_as_list(tokens);
        let ptr = tokens.as_ptr();
        let inline_long = pylong_inline_ok(py);
        // Reuse thread-local `s.utf8` so repeated `decode()` calls perform zero
        // Rust heap allocations (neither `Vec<u32>` nor `Vec<u8>`).
        let fast_res: Option<Bound<'py, PyString>> = Self::with_buffers(|s| unsafe {
            if pyo3::ffi::PyList_Check(ptr) != 0 {
                let n = pyo3::ffi::PyList_GET_SIZE(ptr) as usize;
                if n == 0 {
                    return Some(PyString::new(py, ""));
                }
                // ids that `encode` returned: known from their addresses
                #[cfg(not(any(PyPy, GraalPy)))]
                if let Some(pool) = int_pool::current() {
                    s.out.clear();
                    s.out.reserve(n);
                    if pool.read((*(ptr as *mut pyo3::ffi::PyListObject)).ob_item, n, s.out.as_mut_ptr()) == n {
                        s.out.set_len(n);
                        let r = self.decode_slice_to_pystr(
                            py,
                            &s.out,
                            skip_special_tokens,
                            decode_with_timestamps,
                            time_precision,
                            segment_size,
                            &mut s.utf8,
                        );
                        s.out.clear();
                        if s.out.capacity() > 1 << 18 {
                            s.out = Vec::new();
                        }
                        return Some(r);
                    }
                }
                if !(decode_with_timestamps && self.whisper_ts_begin != u32::MAX) {
                    if let Some(is_ascii) = self.gather_pylist_fused_into(
                        ptr,
                        n,
                        inline_long,
                        skip_special_tokens,
                        &mut s.utf8,
                    ) {
                        let slice = self.strip_decoded(&s.utf8);
                        if is_ascii {
                            return Some(ascii_bytes_to_pystr(py, slice));
                        }
                        if let Some(t) = valid_to_pystr(py, slice) {
                            return Some(t);
                        }
                        if !self.byte_fallback {
                            return Some(replaced_to_pystr(py, slice));
                        }
                        // (`row_to_pystr` needs the ids: read below)
                    }
                    pyo3::ffi::PyErr_Clear();
                }
                // (an item's class may have code that changed the list)
                let n = pyo3::ffi::PyList_GET_SIZE(ptr) as usize;
                if n <= 2048 {
                    let mut stack = [std::mem::MaybeUninit::<u32>::uninit(); 2048];
                    if extract_pylist_u32_into(ptr, n, stack.as_mut_ptr() as *mut u32, inline_long) {
                        let ids = std::slice::from_raw_parts(stack.as_ptr() as *const u32, n);
                        return Some(self.decode_slice_to_pystr(
                            py,
                            ids,
                            skip_special_tokens,
                            decode_with_timestamps,
                            time_precision,
                            segment_size,
                            &mut s.utf8,
                        ));
                    }
                    pyo3::ffi::PyErr_Clear();
                } else {
                    let mut v: Vec<u32> = Vec::with_capacity(n);
                    if extract_pylist_u32_into(ptr, n, v.as_mut_ptr(), inline_long) {
                        v.set_len(n);
                        return Some(self.decode_slice_to_pystr(
                            py,
                            &v,
                            skip_special_tokens,
                            decode_with_timestamps,
                            time_precision,
                            segment_size,
                            &mut s.utf8,
                        ));
                    }
                    pyo3::ffi::PyErr_Clear();
                }
            } else if pyo3::ffi::PyObject_CheckBuffer(ptr) != 0 {
                let mut guard = PyBufGuard {
                    view: std::mem::zeroed(),
                    active: false,
                };
                let flags = pyo3::ffi::PyBUF_ND | pyo3::ffi::PyBUF_STRIDES | pyo3::ffi::PyBUF_FORMAT;
                if pyo3::ffi::PyObject_GetBuffer(ptr, &mut guard.view, flags) == 0 {
                    guard.active = true;
                    if guard.view.ndim == 1
                        && pyo3::ffi::PyBuffer_IsContiguous(&guard.view, b'C' as std::os::raw::c_char) != 0
                        && !guard.view.shape.is_null()
                    {
                        if let Some(kind) = classify_int_buffer(&guard.view) {
                            let count = *guard.view.shape as usize;
                            if count == 0 {
                                return Some(PyString::new(py, ""));
                            }
                            if matches!(kind, IntBufKind::U32) {
                                let ids = std::slice::from_raw_parts(guard.view.buf as *const u32, count);
                                return Some(self.decode_slice_to_pystr(
                                    py,
                                    ids,
                                    skip_special_tokens,
                                    decode_with_timestamps,
                                    time_precision,
                                    segment_size,
                                    &mut s.utf8,
                                ));
                            }
                            if copy_int_buf_to_u32(guard.view.buf as *const u8, count, kind, &mut s.out) {
                                drop(guard);
                                let ids = std::mem::take(&mut s.out);
                                let res = self.decode_slice_to_pystr(
                                    py,
                                    &ids,
                                    skip_special_tokens,
                                    decode_with_timestamps,
                                    time_precision,
                                    segment_size,
                                    &mut s.utf8,
                                );
                                s.out = ids;
                                return Some(res);
                            }
                        }
                    }
                } else {
                    pyo3::ffi::PyErr_Clear();
                }
            }
            None
        });
        if let Some(res) = fast_res {
            return Ok(res);
        }
        let ids: Vec<u32> = tokens.extract()?;
        Ok(Self::with_buffers(|s| {
            self.decode_slice_to_pystr(
                py,
                &ids,
                skip_special_tokens,
                decode_with_timestamps,
                time_precision,
                segment_size,
                &mut s.utf8,
            )
        }))
    }

    /// Decode a contiguous `uint32` buffer (a NumPy array, `array.array("I")`).
    /// `decode` takes these too; this one accepts nothing else.
    fn decode_array<'py>(
        &self,
        py: Python<'py>,
        tokens: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyString>> {
        let view = PyBuffer::<u32>::get(tokens)?;
        if !view.is_c_contiguous() {
            return Err(PyValueError::new_err("decode_array requires a C-contiguous uint32 buffer"));
        }
        let ids = unsafe {
            std::slice::from_raw_parts(view.buf_ptr() as *const u32, view.item_count())
        };
        Ok(Self::with_buffers(|s| {
            self.decode_slice_to_pystr(py, ids, false, false, 0.02, 1500, &mut s.utf8)
        }))
    }

    /// A `DecodeStream`: decodes ids one by one while a model generates them.
    ///
    /// A token may end inside a character, like ` ` plus the first byte of `年`.
    /// Its finished part is returned at once; with `whole_tokens=True` it waits
    /// for the rest, as in the `DecodeStream` of Hugging Face tokenizers.
    #[pyo3(signature = (skip_special_tokens = false, whole_tokens = false))]
    fn decode_stream(slf: Bound<'_, Self>, skip_special_tokens: bool, whole_tokens: bool) -> DecodeStream {
        let _ = slf.borrow().decode_table();
        DecodeStream {
            tok: slf.unbind(),
            skip_special: skip_special_tokens,
            whole: whole_tokens,
            pending: Vec::with_capacity(16),
            held: Vec::new(),
            emitted_any: false,
        }
    }

    /// Size of the vocabulary, special tokens included.
    #[getter]
    fn n_vocab(&self) -> usize {
        self.vocab_size
    }
}

/// Decodes ids one by one, as a model generates them.
///
///     stream = tok.decode_stream()
///     for token_id in generated:
///         print(stream.step(token_id), end="", flush=True)
///     print(stream.flush())
///
/// A character whose bytes are spread over several tokens (emoji, Chinese) is
/// held back until it is complete, so nothing has to be taken back later.
#[pyclass]
pub struct DecodeStream {
    tok: Py<Tokenizer>,
    skip_special: bool,
    /// a token waits until all of it can be shown (see `decode_stream`)
    whole: bool,
    pending: Vec<u8>,
    /// the tokens of `pending`: only for `whole`, and a vocabulary with byte tokens
    held: Vec<u32>,
    emitted_any: bool,
}

impl DecodeStream {
    #[inline]
    fn append_token_bytes(tok: &Tokenizer, skip_special: bool, pending: &mut Vec<u8>, token_id: u32) -> bool {
        if token_id >= tok.whisper_ts_begin {
            if let Some(at) = unfinished_char(pending) {
                pending.truncate(at);
                pending.extend_from_slice("\u{FFFD}".as_bytes());
                return false;
            }
            return true;
        }
        let dt = tok.decode_table();
        let ti = token_id as usize;
        if ti >= dt.len() {
            return true;
        }
        let e = unsafe { *dt.get_unchecked(ti) };
        if skip_special && (e.flags & DEC_FLAG_SPECIAL) != 0 {
            return true;
        }
        if e.len != DEC_OUTLINE_LEN {
            pending.extend_from_slice(&e.data[..e.len as usize]);
        } else {
            let (off, len) = e.outline_span();
            pending.extend_from_slice(&tok.byte_arena[off..off + len]);
        }
        (e.flags & DEC_FLAG_NON_ASCII) == 0
    }

    /// `step` for any token.
    #[inline(never)]
    fn step_any<'py>(&mut self, py: Python<'py>, token_id: u32) -> Bound<'py, PyString> {
        let (strip_space, per_byte) = {
            let tok = self.tok.borrow(py);
            let before = self.pending.len();
            Self::append_token_bytes(&tok, self.skip_special, &mut self.pending, token_id);
            // (a timestamp may have ended a character, see `unfinished_char`)
            if self.pending.len() == before && (before == 0 || token_id < tok.whisper_ts_begin) {
                return PyString::new(py, "");
            }
            if self.whole && tok.byte_fallback {
                self.held.push(token_id);
            }
            (tok.decode_strip_space, tok.byte_fallback)
        };
        if self.whole {
            return self.drain_whole(py, false);
        }
        self.drain_ready(py, strip_space, per_byte)
    }

    /// Take the text of all that is pending if it ends with a finished
    /// character, or in any case if `last`: what the `DecodeStream` of Hugging
    /// Face tokenizers returns (it waits while the text ends with U+FFFD).
    fn drain_whole<'py>(&mut self, py: Python<'py>, last: bool) -> Bound<'py, PyString> {
        /// Whether the text of `b` ends with U+FFFD: its last character starts
        /// at the last byte that does not continue one.
        fn unfinished(b: &[u8]) -> bool {
            let from = b.len().saturating_sub(4);
            match b[from..].iter().rposition(|x| x & 0xC0 != 0x80) {
                Some(k) => std::str::from_utf8(&b[from + k..]).map_or(true, |c| c == "\u{FFFD}"),
                None => !b.is_empty(),
            }
        }
        let tok = self.tok.borrow(py);
        let runs = if tok.byte_fallback && std::str::from_utf8(&self.pending).is_err() {
            Some(tok.byte_runs(self.held.iter().copied()))
        } else {
            None
        };
        let mut text = runs.as_deref().unwrap_or(&self.pending);
        if !self.emitted_any {
            text = tok.strip_decoded(text);
        }
        if text.is_empty() || (!last && unfinished(text)) {
            return PyString::new(py, "");
        }
        let res = bytes_to_pystr(py, text);
        self.emitted_any = true;
        self.pending.clear();
        self.held.clear();
        res
    }

    /// `per_byte`: one U+FFFD for each invalid byte (see `Tokenizer::byte_runs`),
    /// not one for each unfinished character
    #[inline]
    fn drain_ready<'py>(&mut self, py: Python<'py>, strip_space: bool, per_byte: bool) -> Bound<'py, PyString> {
        if !self.emitted_any && !self.pending.is_empty() {
            self.emitted_any = true;
            if strip_space && self.pending[0] == b' ' {
                self.pending.remove(0);
            }
        }
        if self.pending.is_empty() {
            return PyString::new(py, "");
        }
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let res = PyString::new(py, s);
                self.pending.clear();
                res
            }
            Err(err) => {
                if err.error_len().is_none() {
                    let vlen = err.valid_up_to();
                    let res = if vlen == 0 {
                        PyString::new(py, "")
                    } else {
                        // SAFETY: `self.pending[..vlen]` was validated by `from_utf8`.
                        let s = unsafe { std::str::from_utf8_unchecked(&self.pending[..vlen]) };
                        PyString::new(py, s)
                    };
                    if vlen > 0 {
                        self.pending.drain(..vlen);
                    }
                    return res;
                }
                // General case: one or more genuinely ill-formed UTF-8 sequences
                // (maximal-subpart `\u{FFFD}` substitution, holding any trailing
                // incomplete 1..3-byte prefix for the next `.step()`).
                let mut out = String::with_capacity(self.pending.len() + 4);
                let mut pos = 0usize;
                while pos < self.pending.len() {
                    match std::str::from_utf8(&self.pending[pos..]) {
                        Ok(s) => {
                            out.push_str(s);
                            pos = self.pending.len();
                            break;
                        }
                        Err(e) => {
                            let v = e.valid_up_to();
                            if v > 0 {
                                // SAFETY: validated by `from_utf8`.
                                out.push_str(unsafe {
                                    std::str::from_utf8_unchecked(&self.pending[pos..pos + v])
                                });
                                pos += v;
                            }
                            match e.error_len() {
                                Some(bad_len) => {
                                    out.extend(std::iter::repeat_n('\u{FFFD}', if per_byte { bad_len } else { 1 }));
                                    pos += bad_len;
                                }
                                None => break,
                            }
                        }
                    }
                }
                if pos == self.pending.len() {
                    self.pending.clear();
                } else if pos > 0 {
                    self.pending.drain(..pos);
                }
                PyString::new(py, &out)
            }
        }
    }
}

#[pymethods]
impl DecodeStream {
    /// Take the next token id and return the text that is now complete: `""` for
    /// a part of a character, or for a special token that is left out.
    fn step<'py>(&mut self, py: Python<'py>, token_id: u32) -> Bound<'py, PyString> {
        // the usual token: short ASCII text, with nothing held back
        if self.pending.is_empty() {
            let tok = self.tok.borrow(py);
            if let Some(e) = tok.decode_table().get(token_id as usize) {
                let special = self.skip_special && (e.flags & DEC_FLAG_SPECIAL) != 0;
                if (e.flags & DEC_FLAG_NON_ASCII) == 0 && e.len != DEC_OUTLINE_LEN && !special && token_id < tok.whisper_ts_begin {
                    let mut slice = &e.data[..e.len as usize];
                    if !self.emitted_any && !slice.is_empty() {
                        self.emitted_any = true;
                        slice = tok.strip_decoded(slice);
                    }
                    return ascii_bytes_to_pystr(py, slice);
                }
            }
        }
        self.step_any(py, token_id)
    }

    /// `step` for several ids at once: a list, a one-dimensional integer array or
    /// a CPU tensor.
    fn step_many<'py>(&mut self, py: Python<'py>, tokens: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyString>> {
        if self.whole {
            let ids: Vec<u32> = match tokens.extract() {
                Ok(ids) => ids,
                // an array: not a sequence for PyO3
                Err(e) => match tokens.call_method0("tolist") {
                    Ok(list) => list.extract()?,
                    Err(_) => return Err(e),
                },
            };
            {
                let tok = self.tok.borrow(py);
                for t in ids {
                    let before = self.pending.len();
                    Self::append_token_bytes(&tok, self.skip_special, &mut self.pending, t);
                    if tok.byte_fallback && self.pending.len() > before {
                        self.held.push(t);
                    }
                }
            }
            return Ok(self.drain_whole(py, false));
        }
        let ptr = tokens.as_ptr();
        let inline_long = pylong_inline_ok(py);
        let was_empty = self.pending.is_empty();
        let skip_special = self.skip_special;

        let (strip_space, per_byte, all_ascii) = {
            let tok = self.tok.borrow(py);
            let strip_space = tok.decode_strip_space;
            let mut all_ascii = was_empty;
            let mut handled = false;
            unsafe {
                if pyo3::ffi::PyList_Check(ptr) != 0 {
                    let n = pyo3::ffi::PyList_GET_SIZE(ptr) as usize;
                    if n == 0 {
                        return Ok(PyString::new(py, ""));
                    }
                    if was_empty {
                        if let Some(is_ascii) = tok.gather_pylist_fused_into(
                            ptr,
                            n,
                            inline_long,
                            skip_special,
                            &mut self.pending,
                        ) {
                            all_ascii = is_ascii;
                            handled = true;
                        } else {
                            pyo3::ffi::PyErr_Clear();
                            self.pending.clear();
                        }
                    } else {
                        let save_len = self.pending.len();
                        let mut ok = true;
                        for i in 0..n {
                            let Some(id) = id_of_item(ptr, n, i) else {
                                pyo3::ffi::PyErr_Clear();
                                ok = false;
                                break;
                            };
                            Self::append_token_bytes(&tok, skip_special, &mut self.pending, id);
                        }
                        if ok {
                            handled = true;
                        } else {
                            self.pending.truncate(save_len);
                        }
                    }
                } else if pyo3::ffi::PyObject_CheckBuffer(ptr) != 0 {
                    let mut guard = PyBufGuard {
                        view: std::mem::zeroed(),
                        active: false,
                    };
                    let flags = pyo3::ffi::PyBUF_ND | pyo3::ffi::PyBUF_STRIDES | pyo3::ffi::PyBUF_FORMAT;
                    if pyo3::ffi::PyObject_GetBuffer(ptr, &mut guard.view, flags) == 0 {
                        guard.active = true;
                        if guard.view.ndim == 1
                            && pyo3::ffi::PyBuffer_IsContiguous(&guard.view, b'C' as std::os::raw::c_char) != 0
                            && !guard.view.shape.is_null()
                        {
                            if let Some(kind) = classify_int_buffer(&guard.view) {
                                let count = *guard.view.shape as usize;
                                if count == 0 {
                                    return Ok(PyString::new(py, ""));
                                }
                                if matches!(kind, IntBufKind::U32) {
                                    let ids = std::slice::from_raw_parts(guard.view.buf as *const u32, count);
                                    if was_empty {
                                        all_ascii = tok.gather_bytes_single_pass_into(ids, skip_special, &mut self.pending);
                                    } else {
                                        for &t in ids {
                                            Self::append_token_bytes(&tok, skip_special, &mut self.pending, t);
                                        }
                                    }
                                    handled = true;
                                } else {
                                    let mut tmp = Vec::new();
                                    if copy_int_buf_to_u32(guard.view.buf as *const u8, count, kind, &mut tmp) {
                                        if was_empty {
                                            all_ascii = tok.gather_bytes_single_pass_into(&tmp, skip_special, &mut self.pending);
                                        } else {
                                            for &t in &tmp {
                                                Self::append_token_bytes(&tok, skip_special, &mut self.pending, t);
                                            }
                                        }
                                        handled = true;
                                    }
                                }
                            }
                        }
                    } else {
                        pyo3::ffi::PyErr_Clear();
                    }
                }
            }
            if !handled {
                let ids: Vec<u32> = tokens.extract()?;
                if ids.is_empty() {
                    return Ok(PyString::new(py, ""));
                }
                if was_empty {
                    all_ascii = tok.gather_bytes_single_pass_into(&ids, skip_special, &mut self.pending);
                } else {
                    for &t in &ids {
                        Self::append_token_bytes(&tok, skip_special, &mut self.pending, t);
                    }
                }
            }
            (strip_space, tok.byte_fallback, all_ascii)
        };

        if all_ascii && !self.pending.is_empty() {
            let start = if !self.emitted_any {
                self.emitted_any = true;
                usize::from(strip_space && self.pending[0] == b' ')
            } else {
                0
            };
            let res = ascii_bytes_to_pystr(py, &self.pending[start..]);
            self.pending.clear();
            return Ok(res);
        }
        Ok(self.drain_ready(py, strip_space, per_byte))
    }

    /// The end of the stream: return what is still held back. A character that
    /// was never completed becomes U+FFFD, as in `decode`.
    fn flush<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyString> {
        if self.pending.is_empty() {
            return PyString::new(py, "");
        }
        if self.whole {
            return self.drain_whole(py, true);
        }
        let tok = self.tok.borrow(py);
        if tok.byte_fallback {
            // the first bytes of a character, each of them a token
            let n = std::mem::take(&mut self.pending).len();
            self.emitted_any = true;
            return PyString::new(py, &"\u{FFFD}".repeat(n));
        }
        let start = if !self.emitted_any {
            self.emitted_any = true;
            usize::from(tok.decode_strip_space && self.pending[0] == b' ')
        } else {
            0
        };
        let res = bytes_to_pystr(py, &self.pending[start..]);
        self.pending.clear();
        res
    }

    /// Start again, for the next sequence.
    fn reset(&mut self) {
        self.pending.clear();
        self.held.clear();
        self.emitted_any = false;
    }

    /// Number of bytes that are held back.
    #[getter]
    fn pending_bytes(&self) -> usize {
        self.pending.len()
    }

    fn __copy__(&self, py: Python<'_>) -> Self {
        DecodeStream {
            tok: self.tok.clone_ref(py),
            skip_special: self.skip_special,
            whole: self.whole,
            pending: self.pending.clone(),
            held: self.held.clone(),
            emitted_any: self.emitted_any,
        }
    }

    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        self.__copy__(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "DecodeStream(skip_special_tokens={}, {}pending_bytes={})",
            if self.skip_special { "True" } else { "False" },
            if self.whole { "whole_tokens=True, " } else { "" },
            self.pending.len()
        )
    }
}

/// RAII read-only memory-mapped file view (Linux/macOS `mmap` + `MADV_SEQUENTIAL`)
/// with automatic `std::fs::read` fallback for empty files, pipes, or other OSes.
enum FileBytes {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    Mmap { ptr: *mut std::ffi::c_void, len: usize },
    Owned(Vec<u8>),
}

// SAFETY: `Mmap` holds a read-only `MAP_PRIVATE` mapping owned exclusively by this `FileBytes`.
unsafe impl Send for FileBytes {}
unsafe impl Sync for FileBytes {}

impl FileBytes {
    fn open(path: &std::path::Path) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        let len = meta.len() as usize;
        if len == 0 {
            return Ok(Self::Owned(Vec::new()));
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if meta.is_file() {
            use std::os::unix::io::AsRawFd;
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            const MADV_SEQUENTIAL: i32 = 2;
            extern "C" {
                fn mmap(
                    addr: *mut std::ffi::c_void,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut std::ffi::c_void;
                fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
            }
            let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
            let map_failed = (!0usize) as *mut std::ffi::c_void;
            if ptr != map_failed && !ptr.is_null() {
                unsafe {
                    let _ = madvise(ptr, len, MADV_SEQUENTIAL);
                }
                return Ok(Self::Mmap { ptr, len });
            }
        }
        drop(file);
        Ok(Self::Owned(std::fs::read(path)?))
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            Self::Mmap { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr as *const u8, *len) },
            Self::Owned(v) => v.as_slice(),
        }
    }
}

impl Drop for FileBytes {
    fn drop(&mut self) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if let Self::Mmap { ptr, len } = *self {
            extern "C" {
                fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
            }
            unsafe {
                let _ = munmap(ptr, len);
            }
        }
    }
}

enum FileEncodeErr {
    Io(std::io::Error),
    Encode(Result<BadInput, String>),
}

fn file_err_to_pyerr(e: FileEncodeErr) -> PyErr {
    match e {
        FileEncodeErr::Io(io) => PyErr::from(io),
        FileEncodeErr::Encode(Ok(BadInput::Bytes(i))) => {
            PyValueError::new_err(format!("item {i}: bytes are not valid UTF-8"))
        }
        FileEncodeErr::Encode(Ok(BadInput::Wide(_))) => {
            PyValueError::new_err("file bytes are not valid UTF-8")
        }
        FileEncodeErr::Encode(Err(msg)) => PyValueError::new_err(msg),
    }
}

/// Accept `None`, `bytes`/`bytearray`, or `str` as a document separator.
fn extract_sep_arg(sep: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<u8>>> {
    match sep {
        None => Ok(None),
        Some(obj) => {
            if let Ok(b) = obj.extract::<Vec<u8>>() {
                Ok(Some(b))
            } else if let Ok(s) = obj.extract::<String>() {
                Ok(Some(s.into_bytes()))
            } else {
                Err(PyValueError::new_err("separator must be bytes or str"))
            }
        }
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tokenizer>()?;
    m.add_class::<TokenBuffer>()?;
    m.add_class::<DecodeStream>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod perf;

#[cfg(test)]
mod fold_tests {
    use super::*;

    /// Character folding must be exact against the plain canonical byte merge for
    /// ARBITRARY chunks (not only pre-tokenizer output): random mixes of CJK, kana,
    /// hangul, Cyrillic, Latin-1, ASCII and raw/invalid bytes, so every fold sees
    /// every kind of neighbour. Run with
    /// `TUETOKEN_TOKENIZERS=a.json,b.json cargo test --release fold_exact -- --nocapture`
    /// (`FOLD_ITERS` overrides the per-tokenizer chunk count).
    #[test]
    fn fold_exact_random_chunks() {
        let Ok(paths) = std::env::var("TUETOKEN_TOKENIZERS") else {
            eprintln!("fold_exact_random_chunks: TUETOKEN_TOKENIZERS not set, skipping");
            return;
        };
        let iters: usize = std::env::var("FOLD_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(100_000);
        let mut alpha: Vec<Vec<u8>> = Vec::new();
        let mut push = |c: char| alpha.push(c.to_string().into_bytes());
        for c in "的一是不了在人有我他这个们中来上大为和国地到以说时要就出会可也你对生能而子那得于着下自之年过发后作里用道行所然家种事成方多经么去法学如都同现当没动面起看定天分还进好小部其些主样理心她本前开但因只从想实".chars() { push(c); }
        for cp in (0x4E00u32..0x9FA5).step_by(97) { push(char::from_u32(cp).unwrap()); }
        for cp in (0x3041u32..0x30FA).step_by(3) { push(char::from_u32(cp).unwrap()); }
        for cp in (0xAC00u32..0xD7A3).step_by(211) { push(char::from_u32(cp).unwrap()); }
        for c in "приветмирабвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВ".chars() { push(c); }
        for c in "éèàüöñçßøåæœ€£¥©®°±²³µ¶·¼½¾¿×÷‘’“”–—…•™←→↑↓∑√∞≈≠≤≥□■●★☆♥♪、。，！？：；（）《》「」【】".chars() { push(c); }
        for c in " \n\t.,'\"-_abcxyzABCXYZ0123456789".chars() { push(c); }
        for b in [0x80u8, 0xBF, 0xC3, 0xE4, 0xE6, 0xF0, 0xFF] { alpha.push(vec![b]); } // raw / invalid bytes
        let mut rng = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for path in paths.split(',') {
            let t = Tokenizer::new(path).unwrap();
            if t.byte_fallback || t.singleton_eow.is_some() || !t.is_byte_level {
                eprintln!("{path}: not eligible for folding, skipped");
                continue;
            }
            let Some(fold) = t.build_char_fold() else {
                eprintln!("{path}: nothing folds");
                continue;
            };
            let mut s = Scratch::default();
            let (mut checked, mut folded_chunks) = (0usize, 0usize);
            let mut chunk: Vec<u8> = Vec::new();
            for _ in 0..iters {
                chunk.clear();
                let n = 1 + (next() % 48) as usize;
                // mostly one script per chunk (like real text), sometimes mixed
                let mixed = next() % 4 == 0;
                let base = (next() % alpha.len() as u64) as usize;
                for _ in 0..n {
                    let i = if mixed || next() % 8 == 0 {
                        (next() % alpha.len() as u64) as usize
                    } else {
                        (base + (next() % 40) as usize) % alpha.len()
                    };
                    chunk.extend_from_slice(&alpha[i]);
                }
                // reference: every byte as its singleton, canonical heap merge
                let mut want: Vec<u32> = chunk
                    .iter()
                    .filter_map(|&b| (t.singleton[b as usize] >= 0).then(|| t.singleton[b as usize] as u32))
                    .collect();
                bpe::merge_canonical(&mut want, &t.map, &mut s.canon);
                // folded
                let saved = fold_chunk_into(&chunk, &fold, &t.singleton, &mut s.chunk);
                if saved > 0 {
                    folded_chunks += 1;
                }
                s.out.clear();
                t.finish_chunk(&mut s, Merge::Auto);
                assert_eq!(
                    s.out, want,
                    "{path}: fold mismatch on chunk {:?} ({:?})",
                    String::from_utf8_lossy(&chunk), chunk
                );
                checked += 1;
            }
            eprintln!("{path}: {checked} chunks exact ({folded_chunks} had folds)");
        }
    }
}

#[cfg(test)]
mod pretok_reference_tests {
    use super::*;

    const GPT2_PAT: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

    /// Independent reference pre-tokenizer built straight from tokenizer.json with
    /// fancy-regex (no hand-written machines): `Sequence`, `Split(Regex, Isolated)`,
    /// `ByteLevel` (GPT-2 regex when `use_regex`), `Digits`. None = unsupported.
    fn reference_splitter(pre: &serde_json::Value) -> Option<Vec<(fancy_regex::Regex, bool)>> {
        let mut out = Vec::new();
        fn walk(v: &serde_json::Value, out: &mut Vec<(fancy_regex::Regex, bool)>) -> Option<()> {
            match v.get("type")?.as_str()? {
                "Sequence" => {
                    for p in v.get("pretokenizers")?.as_array()? {
                        walk(p, out)?;
                    }
                }
                "Split" => {
                    let r = v.get("pattern")?.get("Regex")?.as_str()?;
                    let inv = v.get("invert").and_then(|x| x.as_bool()) == Some(true);
                    // Isolated keeps matches and gaps; Removed+invert keeps only matches
                    let keep_gaps = match (v.get("behavior")?.as_str()?, inv) {
                        ("Isolated", false) => true,
                        ("Removed", true) => false,
                        _ => return None,
                    };
                    out.push((fancy_regex::Regex::new(&pretok_pipe::onig_to_fancy_pub(r)).ok()?, keep_gaps));
                }
                "ByteLevel" => {
                    if v.get("add_prefix_space").and_then(|x| x.as_bool()) == Some(true) {
                        return None;
                    }
                    if v.get("use_regex").and_then(|x| x.as_bool()).unwrap_or(true) {
                        out.push((fancy_regex::Regex::new(GPT2_PAT).unwrap(), true));
                    }
                }
                "Digits" => {
                    let ind = v.get("individual_digits").and_then(|x| x.as_bool()).unwrap_or(false);
                    out.push((fancy_regex::Regex::new(if ind { r"\p{N}" } else { r"\p{N}+" }).unwrap(), true));
                }
                _ => return None,
            }
            Some(())
        }
        walk(pre, &mut out)?;
        Some(out)
    }

    /// Isolated split of `pieces` by `re` (HF semantics: matches and the gaps
    /// between them all become pieces).
    fn split_isolated(text: &str, pieces: &[(usize, usize)], re: &fancy_regex::Regex, keep_gaps: bool) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for &(a, b) in pieces {
            let s = &text[a..b];
            let mut last = 0;
            for m in re.find_iter(s) {
                let m = m.unwrap();
                if m.start() > last && keep_gaps {
                    out.push((a + last, a + m.start()));
                }
                if m.end() > m.start() {
                    out.push((a + m.start(), a + m.end()));
                }
                last = m.end();
            }
            if last < s.len() && keep_gaps {
                out.push((a + last, b));
            }
        }
        out
    }

    fn random_text(rng: &mut u64, n: usize) -> String {
        const POOL: &[&str] = &[
            "a", "b", "Z", "Q", "x", "é", "É", "ß", "ø", "Ω", "ж", "Ж", "ي", "ह", "\u{0301}", "\u{0915}\u{094D}",
            "漢", "字", "テ", "ス", "한", "🙂", "👍🏽", "\u{1F1E9}\u{1F1EA}",
            // Unicode 15.1 / 16.0 letters and marks (Oniguruma and regex-syntax are 16.0)
            "\u{2EBF0}", "\u{10D4A}", "\u{1E5D0}", "\u{16D43}", "\u{11F04}", "\u{10D69}", "\u{16D40}",
            "0", "1", "7", "9", "٣", "²", "Ⅻ",
            " ", " ", " ", "  ", "\t", "\n", "\n\n", "\r\n", "\r", "\u{a0}", "\u{2028}", "\u{3000}", "\u{200b}", "\u{0b}",
            "'", "'s", "'S", "'t", "'re", "'VE", "'ll", "'d", "'m", "’", "\"", ".", ",", "!", "?", "-", "_", "/", "\\",
            "(", ")", "{", "}", "<", ">", "=", "+", "*", "#", "@", "$", "%", "&", "|", "~", "`", "^", ":", ";",
            "—", "…", "“", "”", "«", "»", "€", "©", "™",
            "the", " the", "The", "HTTPServer", "camelCase", "snake_case", "0x1F", "3.14159", "1,000,000",
            "12345678901234567890", "    ", "        ", "\n    ", "\t\t", "don't", "DON'T", "I'm",
        ];
        let mut s = String::new();
        let mut next = || {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            *rng
        };
        while s.len() < n {
            // runs of one item make long digit / space / letter runs across blocks
            let item = POOL[(next() % POOL.len() as u64) as usize];
            let reps = if next() % 6 == 0 { 1 + next() % 40 } else { 1 };
            for _ in 0..reps {
                s.push_str(item);
            }
        }
        s
    }

    /// End to end against an independent reference: fancy-regex pre-tokenizer
    /// from tokenizer.json + plain canonical BPE per piece, vs the production
    /// `encode_range` (block scanner, record pipeline, caches, folding), with the
    /// same text shifted through all 64 block alignments.
    /// `TUETOKEN_TOKENIZERS=a.json,b.json cargo test --release pretok_reference -- --nocapture`
    #[test]
    fn pretok_reference_all_alignments() {
        let Ok(paths) = std::env::var("TUETOKEN_TOKENIZERS") else {
            eprintln!("pretok_reference_all_alignments: TUETOKEN_TOKENIZERS not set, skipping");
            return;
        };
        let docs: usize = std::env::var("PRETOK_DOCS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
        for path in paths.split(',') {
            let j: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            let Some(pre) = j.get("pre_tokenizer").filter(|v| !v.is_null()) else { continue };
            let t = Tokenizer::new(path).unwrap();
            if t.byte_fallback || t.singleton_eow.is_some() || !t.is_byte_level || !(t.normalizer.is_identity() || t.normalizer.is_unicode_only()) {
                eprintln!("{path}: skipped (not plain byte-level)");
                continue;
            }
            let Some(res) = reference_splitter(pre) else {
                eprintln!("{path}: skipped (pre-tokenizer outside the reference)");
                continue;
            };
            let mut rng = 0xDEADBEEF12345678u64 ^ path.len() as u64;
            let mut s = Scratch::default();
            s.dyn_cache.claim(t.uid);
            let mut cs = bpe::CanonScratch::default();
            let mut checked = 0usize;
            for d in 0..docs {
                let body = random_text(&mut rng, 40 + (d % 7) * 60);
                for shift in 0..64usize {
                    let pre_txt = random_text(&mut rng, shift);
                    // normalize first (NFC etc.); both sides then see the same text
                    let text = t.normalizer.apply(&format!("{pre_txt}{body}")).into_owned();
                    // reference ids
                    let mut pieces = vec![(0usize, text.len())];
                    for (re, keep_gaps) in &res {
                        pieces = split_isolated(&text, &pieces, re, *keep_gaps);
                    }
                    let mut want: Vec<u32> = Vec::new();
                    for &(a, b) in &pieces {
                        let pb = &text.as_bytes()[a..b];
                        if let Some(map) = &t.ignore_lookup {
                            if let Some(&id) = map.get(pb) {
                                want.push(id);
                                continue;
                            }
                        }
                        let mut ids: Vec<u32> = pb.iter().map(|&x| t.singleton[x as usize] as u32).collect();
                        bpe::merge_canonical(&mut ids, &t.map, &mut cs);
                        want.extend_from_slice(&ids);
                    }
                    s.out.clear();
                    t.encode_into_norm(&text, Merge::Auto, true, &mut s);
                    if s.out != want {
                        let k = s.out.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(want.len().min(s.out.len()));
                        panic!(
                            "{path}: shift {shift}: ids differ at token {k}\ngot  {:?}\nwant {:?}\ntext {:?}\npieces {:?}",
                            &s.out[k.saturating_sub(2)..(k + 4).min(s.out.len())],
                            &want[k.saturating_sub(2)..(k + 4).min(want.len())],
                            text,
                            pieces.iter().map(|&(a, b)| &text[a..b]).collect::<Vec<_>>()
                        );
                    }
                    checked += 1;
                }
            }
            eprintln!("{path}: {checked} texts exact ({:?})", t.fast_pretok);
        }
    }
}

#[cfg(test)]
mod long_merge_tests {
    use super::*;

    /// Up to `max` id triples [w, x, y] / [x, y, w] from a tokenizer.json whose
    /// periodic repetition makes merging (x, y) create a lower-ranked pair.
    fn inverted_triples(path: &str, t: &Tokenizer, max: usize) -> Vec<Vec<u32>> {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let (Some(vocab), Some(merges)) = (j["model"]["vocab"].as_object(), j["model"]["merges"].as_array()) else {
            return Vec::new();
        };
        let id = |s: &str| vocab.get(s).and_then(|v| v.as_u64()).map(|v| v as u32);
        let pair = |m: &serde_json::Value| -> Option<(String, String)> {
            match m {
                serde_json::Value::String(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())),
                serde_json::Value::Array(v) => Some((v.first()?.as_str()?.to_string(), v.get(1)?.as_str()?.to_string())),
                _ => None,
            }
        };
        let mut by_left: std::collections::HashMap<u32, Vec<u32>> = Default::default();
        let mut by_right: std::collections::HashMap<u32, Vec<u32>> = Default::default();
        let mut list = Vec::new();
        for m in merges {
            let Some((a, b)) = pair(m) else { continue };
            let (Some(x), Some(y), Some(z)) = (id(&a), id(&b), id(&(a.clone() + &b))) else { continue };
            by_left.entry(x).or_default().push(y);
            by_right.entry(y).or_default().push(x);
            list.push((x, y, z));
        }
        let rank = |a: u32, b: u32| t.map.lookup_rank(a, b);
        let mut out = Vec::new();
        for &(x, y, z) in &list {
            let r = rank(x, y);
            if r == u32::MAX {
                continue;
            }
            for &w in by_right.get(&z).map(|v| v.as_slice()).unwrap_or(&[]) {
                if rank(w, z) < r && rank(w, x) > r && rank(y, w) > r {
                    out.push(vec![w, x, y]);
                    break;
                }
            }
            for &w in by_left.get(&z).map(|v| v.as_slice()).unwrap_or(&[]) {
                if rank(z, w) < r && rank(y, w) > r && rank(w, x) > r {
                    out.push(vec![x, y, w]);
                    break;
                }
            }
            if out.len() >= max {
                break;
            }
        }
        out
    }

    /// The rank bucket queue used for very long pieces must give exactly the
    /// binary heap's result, on monotonic and rank-inverted tables, for long
    /// random / repetitive / periodic / word-salad / CJK byte sequences.
    /// `TUETOKEN_TOKENIZERS=a.json,b.json cargo test --release long_merge -- --nocapture`
    #[test]
    fn long_merge_matches_heap() {
        let Ok(paths) = std::env::var("TUETOKEN_TOKENIZERS") else {
            eprintln!("long_merge_matches_heap: TUETOKEN_TOKENIZERS not set, skipping");
            return;
        };
        let iters: usize = std::env::var("LONG_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
        let mut rng = 0x5DEECE66Du64;
        let mut next = |m: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % m
        };
        let words: &[&str] = &["the", "and", "tion", "ing", "over", "struct", "aa", "a", "ab", "ba", "über", "漢字", "の", "1", "00"];
        for path in paths.split(',') {
            let t = Tokenizer::new(path).unwrap();
            if t.byte_fallback || t.singleton_eow.is_some() || !t.is_byte_level {
                continue;
            }
            let mut s1 = bpe::CanonScratch::default();
            let mut s2 = bpe::CanonScratch::default();
            for it in 0..iters {
                let n = 1000 + next(12000) as usize;
                let mut b: Vec<u8> = Vec::with_capacity(n + 8);
                match it % 6 {
                    0 => while b.len() < n { b.push(b"ACGT"[next(4) as usize]) },
                    1 => while b.len() < n { b.extend_from_slice(words[next(words.len() as u64) as usize].as_bytes()) },
                    2 => { let c = b"ab .x"[next(5) as usize]; b.resize(n, c) },
                    3 => { let per = 1 + next(7) as usize; let pat: Vec<u8> = (0..per).map(|_| b"abcxyz"[next(6) as usize]).collect(); while b.len() < n { b.extend_from_slice(&pat) } },
                    4 => while b.len() < n { b.push(b"0123456789abcdefABCDEF+/"[next(24) as usize]) },
                    _ => while b.len() < n { b.push(next(256) as u8) },
                }
                let base: Vec<u32> = b.iter().filter(|&&x| t.singleton[x as usize] >= 0).map(|&x| t.singleton[x as usize] as u32).collect();
                let mut want = base.clone();
                bpe::merge_canonical_heap(&mut want, &t.map, &mut s1);
                let mut got = base.clone();
                bpe::merge_canonical(&mut got, &t.map, &mut s2);
                assert_eq!(got, want, "{path}: case {it} (kind {}) n={}", it % 6, base.len());
            }
            // Rank-inverted shapes: (x, y) -> z at rank r where a pair of z
            // with a neighbour w ranks below r, repeated as one long piece, so
            // nearly every rank-r merge interrupts its batch (the case that
            // must fall back to the heap instead of going quadratic).
            let trip = inverted_triples(path, &t, 24);
            for (k, ids) in trip.iter().enumerate() {
                let reps = [700usize, 5000, 40000][k % 3];
                let base: Vec<u32> = (0..reps).flat_map(|_| ids.iter().copied()).collect();
                let mut want = base.clone();
                bpe::merge_canonical_heap(&mut want, &t.map, &mut s1);
                let t0 = std::time::Instant::now();
                let mut got = base.clone();
                bpe::merge_canonical(&mut got, &t.map, &mut s2);
                let dt = t0.elapsed();
                assert_eq!(got, want, "{path}: inverted triple {ids:?} x{reps}");
                assert!(dt.as_millis() < 500, "{path}: inverted triple {ids:?} x{reps} took {dt:?}");
            }
            eprintln!("{path}: {iters} long pieces + {} rank-inverted periodic pieces exact", trip.len());
        }
    }
}

#[cfg(test)]
mod non_ascii_tests {
    #[test]
    fn has_non_ascii_matches_scan() {
        let mut buf = [b'a'; 40];
        for n in 0..40 {
            assert!(!super::has_non_ascii(&buf[..n]), "ascii n={n}");
            for pos in 0..n {
                for hi in [0x80u8, 0xC2, 0xFF] {
                    buf[pos] = hi;
                    assert!(super::has_non_ascii(&buf[..n]), "n={n} pos={pos}");
                    // a high byte just outside the slice must not count
                    assert!(!super::has_non_ascii(&buf[pos + 1..n]) || buf[pos + 1..n].iter().any(|&b| b >= 0x80));
                    buf[pos] = b'a';
                }
            }
            if n < 40 {
                buf[n] = 0xFF;
                assert!(!super::has_non_ascii(&buf[..n]), "past-end byte counted n={n}");
                buf[n] = b'a';
            }
        }
    }
}

#[cfg(test)]
mod fold_trigger_tests {
    use super::*;

    /// Mostly-ASCII misses with a few multi-byte characters must not build the
    /// fold table; a switch to CJK text afterwards must build it within a few
    /// thousand misses. `TUETOKEN_TOKENIZERS=a.json cargo test --release fold_trigger`
    #[test]
    fn fold_built_only_for_multibyte_heavy_text() {
        let Ok(paths) = std::env::var("TUETOKEN_TOKENIZERS") else {
            eprintln!("fold_trigger: TUETOKEN_TOKENIZERS not set, skipping");
            return;
        };
        for path in paths.split(',').take(12) {
            let t = Tokenizer::new(path).unwrap();
            if t.byte_fallback || t.singleton_eow.is_some() || !t.is_byte_level {
                continue;
            }
            let mut s = Scratch::default();
            // ~60k distinct English-like misses, 1 in 40 with a curly quote
            for i in 0..60_000u32 {
                let w = if i % 40 == 0 { format!(" word{i}\u{2019}s") } else { format!(" w{i}x{}", i * 7) };
                s.out.clear();
                t.process_chunk(w.as_bytes(), &mut s, Merge::Auto);
            }
            assert!(t.char_fold.get().is_none(), "{path}: fold table built for English-like text");
            // now CJK: distinct 2..6-character runs
            let mut built_after = None;
            for i in 0..20_000u32 {
                let w: String = (0..2 + i % 5).map(|k| char::from_u32(0x4E00 + (i * 31 + k * 977) % 0x5000).unwrap()).collect();
                s.out.clear();
                t.process_chunk(w.as_bytes(), &mut s, Merge::Auto);
                if t.char_fold.get().is_some() {
                    built_after = Some(i);
                    break;
                }
            }
            let n = built_after.unwrap_or_else(|| panic!("{path}: fold table never built for CJK text"));
            assert!(n < 5_000, "{path}: fold table built only after {n} CJK misses");
            eprintln!("{path}: not built for English, built after {n} CJK misses");
        }
    }
}

#[cfg(test)]
mod split_point_tests {
    use super::*;

    /// Pipeline segments are encoded on their own, so their cuts must follow a
    /// lone '\n' (see `pretok_pipe::nl_letter_cut`); BlockScan segments keep
    /// look-ahead into the whole buffer and may also cut after "\n\n".
    #[test]
    fn isolated_split_points_follow_a_lone_newline() {
        let parts = ["x = ''\n\nfrom y", "end.\n\nThe", "a \nb", "a\r\nb", "a\u{a0}\nb", "word\nNext", "\u{4e2d}\nA"];
        let mut text = String::new();
        let mut i = 0usize;
        while text.len() < 3_000_000 {
            text.push_str(parts[i % parts.len()]);
            text.push_str(" filler, 123 ");
            i += 1;
        }
        let b = text.as_bytes();
        let ws_before = |p: usize| {
            let c = b[p - 2];
            c <= b' ' || (c >= 0x80 && b[..p - 1].ends_with("\u{a0}".as_bytes()))
        };
        for seg in [64usize, 1000, 65_536] {
            for unicode in [false, true] {
                let split = |iso| Tokenizer::split_points(b, seg, false, unicode, iso);
                let strict = split(true);
                assert!(strict.len() > 2, "no cuts at seg {seg}");
                for &p in &strict[1..strict.len() - 1] {
                    assert!(b[p - 1] == b'\n' && b[p].is_ascii_alphabetic() && !ws_before(p), "bad cut at {p}: {:?}", &text[p - 4..p + 2]);
                }
                let loose = split(false);
                assert!(loose[1..loose.len() - 1].iter().any(|&p| ws_before(p)), "seg {seg}: BlockScan rule changed");
            }
        }
    }
}

#[cfg(test)]
mod wide_decode_tests {
    use super::*;

    /// Short tokens in one step, against the general classifier.
    #[test]
    fn wide_meta_at_matches() {
        const BYTES: [u8; 30] = [
            0, b'A', 0x7F, 0x80, 0x81, 0x8F, 0x90, 0x9F, 0xA0, 0xA1, 0xBF, 0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xDF, 0xE0, 0xE1, 0xEC, 0xED, 0xEE, 0xEF, 0xF0, 0xF1, 0xF3, 0xF4, 0xF5, 0xF8, 0xFF,
        ];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % n
        };
        let mut complete = 0;
        for i in 0..1_500_000 {
            let len = below(14);
            let mut b: Vec<u8> = Vec::new();
            while b.len() < len {
                if i % 3 == 0 {
                    b.push(BYTES[below(BYTES.len())]);
                } else {
                    let c = char::from_u32([0x80, 0x800, 0x1_0000, 0x11_0000][below(4)] - 1 - below(0x100) as u32).unwrap_or('x');
                    b.extend(c.to_string().bytes());
                }
            }
            b.truncate(len);
            // what follows a token must not matter
            let want = wide_meta(&b);
            b.extend((0..below(20)).map(|_| BYTES[below(BYTES.len())]));
            assert_eq!(wide_meta_at(&b, 0, len), want, "{:x?}", &b[..len]);
            complete += (want.0 & WM_COMPLETE != 0) as usize;
        }
        assert!(complete > 300_000, "{complete}");
    }

    /// The per-token UTF-8 automaton (`wide_meta` + `wide_plan`) must decide
    /// validity, char count and `str` kind of a row exactly as decoding the
    /// row's concatenated bytes does, and `decode_piece` must rebuild the
    /// chars: rows are real text cut into random pieces (every boundary
    /// range: E0/ED/F0/F4 seconds, Latin-1, astral), with mutations.
    #[test]
    fn wide_plan_matches_utf8_decoding() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let ranges: [(u32, u32); 14] = [
            (0x20, 0x7E), (0xA0, 0xFF), (0x100, 0x7FF), (0x800, 0x8FF), (0xFFF, 0x1000), (0x4E00, 0x9FFF),
            (0xD000, 0xD7FF), (0xE000, 0xE0FF), (0xFF00, 0xFFFF), (0x10000, 0x100FF), (0x3FFFF, 0x40000),
            (0xFFF00, 0x100000), (0x10FF00, 0x10FFFF), (0x0, 0x7F),
        ];
        let mut vocab: Vec<Vec<u8>> = (0u16..256).map(|b| vec![b as u8]).collect();
        let mut index: HashMap<Vec<u8>, u32> = vocab.iter().enumerate().map(|(i, v)| (v.clone(), i as u32)).collect();
        let mut rows: Vec<Vec<u32>> = Vec::new();
        for _ in 0..60_000 {
            let nch = 1 + rnd(12) as usize;
            let mut text = String::new();
            for _ in 0..nch {
                let (lo, hi) = ranges[rnd(ranges.len() as u64) as usize];
                if let Some(c) = char::from_u32(lo + rnd((hi - lo + 1) as u64) as u32) {
                    text.push(c);
                }
            }
            let mut b = text.into_bytes();
            match rnd(10) {
                0 if !b.is_empty() => {
                    let i = rnd(b.len() as u64) as usize;
                    b[i] = rnd(256) as u8;
                }
                1 if !b.is_empty() => {
                    b.remove(rnd(b.len() as u64) as usize);
                }
                _ => {}
            }
            let mut row = Vec::new();
            let mut i = 0usize;
            while i < b.len() {
                let l = (1 + rnd(5) as usize).min(b.len() - i);
                let piece = b[i..i + l].to_vec();
                let id = *index.entry(piece.clone()).or_insert_with(|| {
                    vocab.push(piece);
                    (vocab.len() - 1) as u32
                });
                row.push(id);
                i += l;
            }
            rows.push(row);
        }
        let (meta, piece): (Vec<u32>, Vec<u16>) = vocab.iter().map(|v| wide_meta(v)).unzip();
        let w = WideDecode { meta, piece, e2: Vec::new(), arena2: Vec::new() };
        let (mut valid, mut split) = (0usize, 0usize);
        for row in &rows {
            let bytes: Vec<u8> = row.iter().flat_map(|&t| vocab[t as usize].iter().copied()).collect();
            let want = std::str::from_utf8(&bytes).ok().map(|t| {
                let mx = t.chars().map(|c| c as u32).max().unwrap_or(0);
                (t.chars().count(), if mx < 0x80 { 0 } else if mx < 0x100 { 1 } else if mx < 0x10000 { 2 } else { 3 })
            });
            let got = Tokenizer::wide_plan(&w, row, false);
            assert_eq!(got, want, "row {:?} bytes {:x?}", row, bytes);
            if let Some(t) = want.and(std::str::from_utf8(&bytes).ok()) {
                valid += 1;
                // decode_piece's carry decoder over every token rebuilds the text
                let (mut cp, mut need, mut out) = (0u32, 0u32, Vec::new());
                for &tk in row {
                    utf8_carry(&vocab[tk as usize], &mut cp, &mut need, |c| out.push(c));
                }
                assert_eq!(out, t.chars().map(|c| c as u32).collect::<Vec<_>>());
                split += row.iter().any(|&tk| w.meta[tk as usize] & WM_COMPLETE == 0) as usize;
            }
        }
        assert!(valid > 30_000 && split > 20_000, "valid {valid} split {split}");
    }
}

#[cfg(test)]
mod cut_tests {
    use super::*;

    /// Every position the cut filter reports (any byte position, valid
    /// character boundary or not) is spanned by no merge pair (brute force
    /// over the vocabulary), and encoding long chunks through their cut points
    /// equals the plain chunk encoding.
    /// `TUETOKEN_TOKENIZERS=a.json,b.json cargo test --release cut_points -- --nocapture`
    /// (`CUT_ITERS` overrides the per-tokenizer chunk count).
    #[test]
    fn cut_points_exact() {
        let Ok(paths) = std::env::var("TUETOKEN_TOKENIZERS") else {
            eprintln!("cut_points_exact: TUETOKEN_TOKENIZERS not set, skipping");
            return;
        };
        let iters: usize = std::env::var("CUT_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
        let mut alpha: Vec<Vec<u8>> = Vec::new();
        let mut push = |c: char| alpha.push(c.to_string().into_bytes());
        for c in "的一是不了在人有我他这个们中来上大为和国地到以说时要就出会可也你对生能而子那得于着下自之年过发后作里用道行所然家种事成方多经么去法学如都同现当没动面起看定天分还进好小部其些主样理心她本前开但因只从想实".chars() { push(c); }
        for cp in (0x4E00u32..0x9FA5).step_by(89) { push(char::from_u32(cp).unwrap()); }
        for c in "のにはをたがでてとしれさあるいうかなこもっすまよりおくけやらんだ日本語東京ですますアイウエオカキクケコサシスセソタチツテトナニヌネノマミムメモラリルレロンー".chars() { push(c); }
        for cp in (0x3041u32..0x30FA).step_by(5) { push(char::from_u32(cp).unwrap()); }
        for cp in (0x0E01u32..0x0E5B).step_by(2) { push(char::from_u32(cp).unwrap()); }
        for cp in (0xAC00u32..0xD7A3).step_by(307) { push(char::from_u32(cp).unwrap()); }
        for c in "приветмирабвгдеёжзийклмнопрстуфхцчшщъыьэюяمرحباالعربيةéèàüöñçßøåæœ€£¥©®°±²³µ¶·×÷‘’“”–—…•™←→∑√∞≈≠≤≥□■●★☆♥♪、。，！？：；（）《》「」【】😀🎉🇩🇪".chars() { push(c); }
        for c in " \n\t.,'\"-_abcxyzABCXYZ0123456789".chars() { push(c); }
        for b in [0x80u8, 0xBF, 0xC3, 0xE3, 0xE4, 0xE6, 0xF0, 0xFF] { alpha.push(vec![b]); } // raw / invalid bytes
        let mut rng = 0x2545F4914F6CDD1Du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for path in paths.split(',') {
            let t = Tokenizer::new(path).unwrap();
            let Some(cf) = t.build_cut_filter() else {
                eprintln!("{path}: cut filter not applicable, skipped");
                continue;
            };
            let _ = t.cut.set(t.build_cut_filter());
            let mut ids: FxHashMap<&[u8], Vec<u32>> = FxHashMap::default();
            let mut maxlen = 1usize;
            for (id, &(o, l)) in t.byte_span.iter().enumerate() {
                if l > 0 {
                    ids.entry(&t.byte_arena[o as usize..(o + l) as usize]).or_default().push(id as u32);
                    maxlen = maxlen.max(l as usize);
                }
            }
            let spanned = |c: &[u8], p: usize| -> bool {
                for i in p.saturating_sub(maxlen)..p {
                    let Some(la) = ids.get(&c[i..p]) else { continue };
                    for j in p + 1..=c.len().min(p + maxlen) {
                        let Some(lb) = ids.get(&c[p..j]) else { continue };
                        for &a in la {
                            for &b in lb {
                                if t.map.lookup_rank(a, b) != u32::MAX {
                                    return true;
                                }
                            }
                        }
                    }
                }
                false
            };
            let mut s = Scratch::default();
            let (mut bnd, mut cuts, mut brute, mut long_chunks, mut cut_chunks) = (0usize, 0usize, 0usize, 0usize, 0usize);
            let mut chunk: Vec<u8> = Vec::new();
            for it in 0..iters {
                chunk.clear();
                let n = 6 + (next() % 60) as usize;
                let mixed = next() % 5 == 0;
                let base = (next() % alpha.len() as u64) as usize;
                for _ in 0..n {
                    let i = if mixed || next() % 6 == 0 {
                        (next() % alpha.len() as u64) as usize
                    } else {
                        // mostly characters near `base` (same script)
                        (base + (next() % 24) as usize) % alpha.len()
                    };
                    chunk.extend_from_slice(&alpha[i]);
                }
                let c = &chunk[..];
                let check = it % 4 == 0;
                let mut any_cut = false;
                for p in 3..(c.len() + 1).saturating_sub(3) {
                    if c[p - 1] & 0xC0 != 0x80 || c[p] & 0xF0 != 0xE0 {
                        assert!(!cf.is_cut(c, p), "{path}: cut at an untested position {p}");
                        continue;
                    }
                    bnd += 1;
                    if cf.is_cut(c, p) {
                        cuts += 1;
                        any_cut = true;
                        if check {
                            brute += 1;
                            assert!(!spanned(c, p), "{path}: filter cut at {p} is spanned: {:?}", String::from_utf8_lossy(c));
                        }
                    }
                }
                if c.len() > chunk_table::MAX_KEY {
                    long_chunks += 1;
                    cut_chunks += any_cut as usize;
                    s.out.clear();
                    t.process_chunk(c, &mut s, Merge::Auto);
                    let want = s.out.clone();
                    s.out.clear();
                    s.cut_miss = 0; // always take the cut path here
                    let _ = t.process_long(c, 0, c.len(), c.len(), &mut s);
                    assert_eq!(s.out, want, "{path}: {:?}", String::from_utf8_lossy(c));
                }
            }
            eprintln!(
                "{path}: {cuts}/{bnd} tested positions are cuts ({:.1}%), {brute} brute-force verified; {long_chunks} long chunks equal ({cut_chunks} with cuts)",
                100.0 * cuts as f64 / bnd.max(1) as f64
            );
            assert!(cuts > bnd / 10 && cut_chunks > long_chunks / 4, "{path}: too few cuts to test anything");
        }
    }
}
