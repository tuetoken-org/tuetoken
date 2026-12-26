//! Vector pipeline (x86-64, AVX-512).
//!
//! A batch of chunks, from one text or many, goes through short loops, each
//! without a branch that depends on a single chunk:
//! 1. scan: chunk ends, 512 bytes per step (`wide.rs`);
//! 2. keys and table slots, four chunks per step;
//! 3. lookup, four per step: each chunk gets 16 bytes, up to three tokens and
//!    their number; what is not in its home slot is listed;
//! 4. the listed chunks: other slots, packed entries, long chunks;
//! 5. emit: the tokens of four chunks with one compress.
//!
//! New words wait in a queue with their place in the output; up to 64 of them
//! are merged at once (`bpe_x16.rs`), stored, and spliced in.
use super::*;
use bpe::x16;
use std::arch::x86_64::*;

/// Chunks per batch, and the fewest a scan is asked for.
const WCAP: usize = 256;
const WMIN: usize = 64;
/// Chunks a scan may return beyond its limit (one window), padding stores.
const WSLACK: usize = 512 + 64;
const WMAX: usize = WCAP + WSLACK;
/// How many chunks ahead of the lookup their slots are prefetched.
const WPF: usize = 32;
/// Words merged together.
const QCAP: usize = x16::LANES * x16::GROUPS;
/// Fewer new words than this go through the scalar merge.
const QMIN: usize = 6;
/// The same for words over 15 bytes.
const LMIN: usize = 8;
/// Most tokens written behind the first waiting word before the queue is
/// flushed anyway (they all move when the words are spliced in).
const QSPAN: usize = 1 << 14;
/// Shorter texts are cut into chunks by the block scanner.
const WINDOW_MIN: usize = wide::TAIL_MIN;
/// `cnt` of a new word
const NEW: u32 = u32::MAX;

/// Per-thread state of the pipeline. All arrays are written before they are
/// read, batch by batch.
#[repr(C, align(64))]
pub(crate) struct Engine {
    /// of the text that is being added: `ends[0]` = start of the first chunk,
    /// `ends[1 + i]` = end of chunk `i`
    ends: [u32; WMAX + 8],
    /// up to three tokens of chunk `i`, then their number times 4, plus 2 (the
    /// second half of a table slot)
    pay: [[u32; 4]; WMAX + 4],
    /// home slot
    slot: [u64; WMAX + WPF + 8],
    /// table keys (zero for chunks over 15 bytes)
    keys: [[u64; 2]; WMAX + 4],
    /// chunks of 16..=31 bytes; their keys, hashes and slots
    long: [u32; WMAX + 4],
    long_key: [[u64; 4]; WMAX],
    long_hash: [u64; WMAX],
    long_slot: [u64; WMAX],
    /// short chunks that are not in their home slot
    open: [u32; WMAX + 4],
    /// chunks whose tokens are not in `pay` are marked here; `cnt` is their
    /// number (`NEW`: not known yet), and they are in `side`, or from
    /// `side[i][0]` on in `Scratch::side` if they are more than 8
    mark: [u64; WMAX / 64 + 2],
    cnt: [u32; WMAX + 4],
    side: [[u32; 8]; WMAX + 4],
    /// first chunk and number of each text in the batch
    texts: [(u32, u32); WMAX / 4 + 4],
    q: Novel,
}

impl Engine {
    #[cold]
    fn new() -> Box<Self> {
        // SAFETY: plain integers
        unsafe {
            let l = std::alloc::Layout::new::<Self>();
            let p = std::alloc::alloc_zeroed(l) as *mut Self;
            if p.is_null() {
                std::alloc::handle_alloc_error(l);
            }
            Box::from_raw(p)
        }
    }

    /// Take the tokens `s.out[st..]` as those of chunk `i`.
    #[inline]
    fn keep(&mut self, i: usize, st: usize, s: &mut Scratch) {
        let t = &s.out[st..];
        self.cnt[i] = t.len() as u32;
        self.mark[i / 64] |= 1 << (i % 64);
        self.pay[i][3] = 0;
        if t.len() <= 8 {
            self.side[i][..t.len()].copy_from_slice(t);
        } else {
            self.side[i][0] = s.side.len() as u32;
            s.side.extend_from_slice(t);
        }
        s.out.truncate(st);
    }
}

/// New words that wait to be encoded.
#[repr(C, align(64))]
struct Novel {
    /// their tokens, and how many
    toks: [[u32; 32]; QCAP],
    cnt: [u32; QCAP],
    n: usize,
    /// their table keys (bytes and length), short ones in the first half
    keys: [[u64; 4]; QCAP],
    len: [u8; QCAP],
    /// tokens in `Scratch::out` before each word, and its text
    at: [usize; QCAP],
    text: [u32; QCAP],
    /// words for the merge kernel, by length
    order: [u8; QCAP],
    words: x16::Words,
    grid: x16::Grid,
}

/// Slot for chunks without an inline key: matches the zero key, no tokens.
#[repr(align(64))]
struct Dummy([u32; 16]);
static DUMMY: Dummy = Dummy([0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2]);

/// `len << 248` for chunks of 16..=31 bytes
#[repr(align(32))]
struct LenTop([[u8; 32]; 32]);
static LEN_TOP: LenTop = {
    let mut t = [[0u8; 32]; 32];
    let mut i = 0;
    while i < 32 {
        t[i][31] = i as u8;
        i += 1;
    }
    LenTop(t)
};

/// The bytes of a table key.
#[inline(always)]
fn key_bytes<const N: usize, const M: usize>(k: [u64; N]) -> [u8; M] {
    let mut b = [0u8; M];
    for (b, k) in b.chunks_exact_mut(8).zip(k) {
        b.copy_from_slice(&k.to_le_bytes());
    }
    b
}

/// One run of the pipeline over any number of texts. `counts[i]` grows by the
/// number of tokens of text `i`; with `OUT` the tokens are appended to
/// `Scratch::out` in order. Both are complete after [`Self::finish`].
pub(crate) struct WideRun<'t> {
    t: &'t Tokenizer,
    eng: Box<Engine>,
    view: chunk_table::View<'t, 3>,
    lview: chunk_table::LongView<'t>,
    /// chunks (a multiple of 4), long chunks and texts in the batch
    n: usize,
    nl: usize,
    nt: usize,
}

impl Tokenizer {
    /// Can this CPU run the vector pipeline?
    #[inline]
    pub(crate) fn avx512_ok() -> bool {
        use std::sync::OnceLock;
        static OK: OnceLock<bool> = OnceLock::new();
        *OK.get_or_init(wide::supported)
    }

    /// The table of cut points between 3-byte characters, built once this
    /// thread has seen `AFTER` windows of Chinese or Japanese without it.
    #[cold]
    fn want_pair_cuts(&self, s: &mut Scratch, windows: u32) -> Option<&cut::PairCuts> {
        const AFTER: u32 = 64;
        s.cut_windows = s.cut_windows.saturating_add(windows);
        if s.cut_windows < AFTER {
            return None;
        }
        let build = || {
            if self.byte_fallback || self.singleton_eow.is_some() || !self.is_byte_level || self.raw_merges.is_empty() || std::env::var_os("TUETOKEN_NO_CUT").is_some() {
                return None;
            }
            // `ignore_merges`: a chunk that is a token as a whole is not merged
            let mut own = Vec::new();
            if self.ignore_merges {
                let edge = |c: &[u8]| c[0] & 0xF0 == 0xE0;
                for (t, &(o, l)) in self.byte_span.iter().enumerate() {
                    let b = &self.byte_arena[o as usize..(o + l) as usize];
                    if l >= 3 && (edge(b) || edge(&b[b.len() - 3..])) && !self.token_merges_to_self(t as u32, s) {
                        own.push(t as u32);
                    }
                }
            }
            Some(cut::PairCuts::build(&self.raw_merges, &self.byte_span, &self.byte_arena, own.into_iter()))
        };
        self.pair_cuts.get_or_init(build).as_deref()
    }

    /// `encode_range` with the vector pipeline.
    pub(crate) fn encode_range_wide(&self, bytes: &[u8], start: usize, stop: usize, s: &mut Scratch) {
        let mut run = WideRun::new(self, s);
        run.add::<true>(bytes, start, stop, false, 0, s, &mut [0]);
        run.finish::<true>(s, &mut [0]);
    }
}

impl<'t> WideRun<'t> {
    /// Needs `Tokenizer::avx512_ok()`.
    pub(crate) fn new(t: &'t Tokenizer, s: &mut Scratch) -> Self {
        assert!(Tokenizer::avx512_ok());
        let eng = s.engine.take().unwrap_or_else(Engine::new);
        WideRun { t, eng, view: t.learned.view(), lview: t.long_table.view(), n: 0, nl: 0, nt: 0 }
    }

    pub(crate) fn finish<const OUT: bool>(mut self, s: &mut Scratch, counts: &mut [usize]) {
        self.settle::<OUT>(s, counts);
        s.engine = Some(self.eng);
    }

    /// Encode everything that was added so far.
    fn settle<const OUT: bool>(&mut self, s: &mut Scratch, counts: &mut [usize]) {
        self.flush::<OUT>(s, counts);
        if self.eng.q.n != 0 {
            // SAFETY: AVX-512 checked in `new`
            unsafe { self.t.novel_flush::<OUT>(&mut self.eng.q, s, counts) };
        }
    }

    /// Add `bytes[start..stop]` as (a part of) text `ti`. `stop` is a chunk
    /// boundary of `bytes`. False if `check` is set and it is not UTF-8.
    pub(crate) fn add<const OUT: bool>(&mut self, bytes: &[u8], start: usize, stop: usize, check: bool, ti: usize, s: &mut Scratch, counts: &mut [usize]) -> bool {
        debug_assert!(stop <= bytes.len() && bytes.len() <= u32::MAX as usize);
        let t = self.t;
        let kind = t.kind;
        if start >= stop {
            return true;
        }
        if stop - start < WINDOW_MIN || !wide::covers(kind) {
            let mut scan = blockscan::Scan::new_checked(start, check);
            let mut a = start;
            while a < stop {
                if self.n > WCAP - WMIN {
                    self.flush::<OUT>(s, counts);
                }
                let k = scan.fill(kind, bytes, stop, &mut self.eng.ends[1..], 0, WCAP - self.n);
                if k == 0 {
                    break;
                }
                let first = a;
                a = self.eng.ends[k] as usize;
                self.chunks(bytes, first, k, ti, s);
            }
            return scan.finish_utf8(bytes, stop);
        }
        let mut cx = wide::Cx::new(t.pair_cuts.get().and_then(|c| c.as_deref()), check);
        // chunks to take from the block scanner after a window that gave none
        let mut back = 1usize;
        let mut pos = start;
        while pos < stop {
            if self.n > WCAP - WMIN {
                self.flush::<OUT>(s, counts);
            }
            let limit = WCAP - self.n;
            let first = pos;
            let mut k = 0usize;
            while pos < stop && k < limit {
                let mut lim = limit;
                if stop - pos >= WINDOW_MIN {
                    // SAFETY: AVX-512 checked in `new`; `ends` has room for
                    // `limit` and one window more
                    let (k1, p1, stuck) = unsafe { wide::fill(kind, bytes, pos, stop, self.eng.ends.as_mut_ptr().add(1), k, limit, &mut cx) };
                    if k1 > k + 64 {
                        back = 1;
                    }
                    (k, pos) = (k1, p1);
                    if !stuck {
                        continue;
                    }
                    lim = limit.min(k + back);
                    back = (back * 4).min(256);
                }
                let mut scan = blockscan::Scan::new_checked(pos, check);
                let k1 = scan.fill(kind, bytes, stop, &mut self.eng.ends[1..], k, lim);
                debug_assert!(k1 > k);
                k = k1;
                pos = self.eng.ends[k] as usize;
                cx.bad |= !scan.finish_utf8(bytes, pos);
            }
            self.chunks(bytes, first, k, ti, s);
            if cx.cjk != 0 {
                cx.cuts = t.want_pair_cuts(s, std::mem::take(&mut cx.cjk));
            }
        }
        !cx.bad
    }

    /// Add the `k` chunks of `bytes` that begin at `first` and end at
    /// `ends[1..=k]`.
    #[inline]
    fn chunks(&mut self, bytes: &[u8], first: usize, k: usize, ti: usize, s: &mut Scratch) {
        if k == 0 {
            return;
        }
        let eng = &mut *self.eng;
        eng.ends[0] = first as u32;
        if self.n == 0 {
            self.view = self.t.learned.view();
            self.lview = self.t.long_table.view();
        }
        if self.nt == 0 || eng.texts[self.nt - 1].1 != ti as u32 {
            eng.texts[self.nt] = (self.n as u32, ti as u32);
            self.nt += 1;
        }
        // SAFETY: AVX-512 checked in `new`; `n + k < WMAX`
        unsafe {
            let nl = Self::keys(bytes, eng, self.n, k, self.nl, self.view);
            if nl != self.nl {
                self.nl = self.t.wide_long_keys(bytes, eng, self.n, self.nl, nl, s, self.lview);
            }
        }
        self.n += k.next_multiple_of(4);
    }

    /// Take the batch through the other stages.
    #[inline]
    fn flush<const OUT: bool>(&mut self, s: &mut Scratch, counts: &mut [usize]) {
        if self.n == 0 {
            return;
        }
        let (n, nl, nt) = (self.n, self.nl, self.nt);
        (self.n, self.nl, self.nt) = (0, 0, 0);
        let eng = &mut *self.eng;
        // SAFETY: AVX-512 checked in `new`
        unsafe {
            let no = Self::lookup(eng, n);
            if nl != 0 {
                self.t.wide_longs(eng, nl, s, self.lview);
            }
            if no != 0 {
                self.t.wide_open(eng, no, s, self.view);
            }
            eng.texts[nt].0 = n as u32;
            self.t.wide_emit::<OUT>(eng, nt, s, counts);
        }
        s.side.clear();
    }

    /// Keys and home slots of `k` chunks, as chunks `base..` of the batch,
    /// padded to a multiple of 4. Appends those over 15 bytes to `long[nl..]`
    /// and returns its length.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn keys(bytes: &[u8], eng: &mut Engine, base: usize, k: usize, mut nl: usize, view: chunk_table::View<'_, 3>) -> usize {
        let bp = bytes.as_ptr();
        // empty chunks behind the last one
        let last = _mm_set1_epi32(eng.ends[k] as i32);
        _mm_storeu_si128(eng.ends.as_mut_ptr().add(k + 1) as *mut _, last);
        let ep = eng.ends.as_ptr();
        let kp = eng.keys.as_mut_ptr().add(base) as *mut u64;
        let sp = eng.slot.as_mut_ptr().add(base);
        let lp = eng.long.as_mut_ptr();
        // groups whose four 16-byte loads stay inside the text
        let mut m = k.next_multiple_of(4);
        while m > 0 && *ep.add(m) as usize + 16 > bytes.len() {
            m -= 4;
        }
        let lane = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        // byte 4j of the four lengths to all 16 bytes of lane j
        let spread = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_set1_epi8(0)), _mm_set1_epi8(4))),
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_set1_epi8(8)), _mm_set1_epi8(12)),
        );
        let top = _mm512_set_epi64(0xFF << 56, 0, 0xFF << 56, 0, 0xFF << 56, 0, 0xFF << 56, 0);
        let mul = _mm512_set1_epi64(0x9E37_79B9_7F4A_7C15u64 as i64);
        let sh = _mm_cvtsi32_si128(view.shift() as i32);
        let table = _mm512_set1_epi64(view.base_addr() as i64);
        let evens = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);
        let dummy = _mm256_set1_epi64x(DUMMY.0.as_ptr() as i64);
        let mut iv = _mm_add_epi32(_mm_setr_epi32(0, 1, 2, 3), _mm_set1_epi32(base as i32));
        let mut i = 0;
        while i < k {
            let e = _mm_loadu_si128(ep.add(i + 1) as *const _);
            let a = _mm_loadu_si128(ep.add(i) as *const _);
            let len = _mm_sub_epi32(e, a);
            // chunks over 15 bytes, or none (wraps around)
            let none = _mm_cmpgt_epu32_mask(_mm_sub_epi32(len, _mm_set1_epi32(1)), _mm_set1_epi32(14));
            let long = _mm_mask_cmpneq_epi32_mask(none, len, _mm_setzero_si128());
            let t = if i < m {
                let ld = |j: usize| _mm_loadu_si128(bp.add(*ep.add(i + j) as usize) as *const _);
                _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld(0)), ld(1))),
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld(2)), ld(3)),
                )
            } else {
                // near the end of the text only the bytes of the chunks
                let ld = |j: usize| {
                    let a = *ep.add(i + j);
                    _mm_maskz_loadu_epi8(_bzhi_u32(0xFFFF, (*ep.add(i + j + 1) - a).min(16)) as u16, bp.wrapping_add(a as usize) as *const _)
                };
                _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld(0)), ld(1))),
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld(2)), ld(3)),
                )
            };
            // lengths as bytes, capped at 255
            let lb = _mm512_permutexvar_epi8(spread, _mm512_castsi128_si512(_mm_min_epu32(len, _mm_set1_epi32(255))));
            let key = _mm512_maskz_mov_epi8(_mm512_cmpgt_epu8_mask(lb, lane), t);
            // key | (len & top byte); nothing for the long ones
            let short = _mm512_cmple_epu64_mask(lb, _mm512_set1_epi64(0x0F0F_0F0F_0F0F_0F0F));
            let key = _mm512_maskz_ternarylogic_epi64::<0xF8>(short, key, lb, top);
            // hash = (lo ^ hi.rotl(32)) * K, in the low qword of each lane
            let x = _mm512_xor_si512(key, _mm512_shuffle_epi32::<0b00_00_10_11>(key));
            let h = _mm512_mullo_epi64(x, mul);
            let adr = _mm512_add_epi64(table, _mm512_slli_epi64::<5>(_mm512_srl_epi64(h, sh)));
            let adr = _mm256_mask_mov_epi64(_mm512_castsi512_si256(_mm512_permutexvar_epi64(evens, adr)), none, dummy);
            _mm512_storeu_si512(kp.add(2 * i) as *mut _, key);
            _mm256_storeu_si256(sp.add(i) as *mut _, adr);
            _mm_storeu_si128(lp.add(nl) as *mut _, _mm_maskz_compress_epi32(long, iv));
            nl += long.count_ones() as usize;
            iv = _mm_add_epi32(iv, _mm_set1_epi32(4));
            i += 4;
        }
        nl
    }

    /// Look up chunks `0..n`, four per step. Lists those that are not in their
    /// home slot with 1-3 tokens, returns their number.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn lookup(eng: &mut Engine, n: usize) -> usize {
        for p in &mut eng.slot[n..n + WPF + 4] {
            *p = DUMMY.0.as_ptr() as u64;
        }
        let kp = eng.keys.as_ptr() as *const u64;
        let sp = eng.slot.as_ptr();
        let pp = eng.pay.as_mut_ptr();
        let op = eng.open.as_mut_ptr();
        for j in 0..WPF.min(n) {
            chunk_table::prefetch(*sp.add(j) as *const u8);
        }
        let two = _mm512_set_epi32(2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0);
        let meta_bits = _mm512_set_epi32(!12, 0, 0, 0, !12, 0, 0, 0, !12, 0, 0, 0, !12, 0, 0, 0);
        // SAFETY: tokens + state are one aligned 16-byte load, and a published
        // state means that both halves are final.
        macro_rules! four { ($q:expr, $o:literal) => {{
            let ld = |p: *const __m128i| std::ptr::read_volatile(p);
            _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld($q[0].add($o))), ld($q[1].add($o)))),
                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld($q[2].add($o))), ld($q[3].add($o))),
            )
        }}; }
        let mut iv = _mm_setr_epi32(0, 1, 2, 3);
        let mut no = 0usize;
        let mut i = 0;
        while i < n {
            for j in 0..4 {
                chunk_table::prefetch(*sp.add(i + WPF + j) as *const u8);
            }
            let a: [*const __m128i; 4] = [*sp.add(i) as _, *sp.add(i + 1) as _, *sp.add(i + 2) as _, *sp.add(i + 3) as _];
            let pay = four!(a, 1);
            // 0 iff the keys match and every state is 2, 6, 10 or 14 (0-3 tokens)
            let d = _mm512_xor_si512(four!(a, 0), _mm512_loadu_si512(kp.add(2 * i) as *const _));
            let bad = _mm512_ternarylogic_epi64::<0xF8>(d, _mm512_sub_epi32(pay, two), meta_bits);
            let b = _mm512_test_epi64_mask(bad, bad) as u32;
            _mm512_storeu_si512(pp.add(i) as *mut _, pay);
            let fail = _pext_u32(b | b >> 1, 0x55);
            _mm_storeu_si128(op.add(no) as *mut _, _mm_maskz_compress_epi32(fail as u8, iv));
            no += fail.count_ones() as usize;
            iv = _mm_add_epi32(iv, _mm_set1_epi32(4));
            i += 4;
        }
        no
    }
}

impl Tokenizer {
    /// Keys, hashes and slots of the long chunks `long[from..nl]` of a text
    /// whose first chunk is `base`. Chunks that are too long for a key are
    /// encoded here and taken off the list. Returns its new length.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
    #[inline(never)]
    unsafe fn wide_long_keys(&self, bytes: &[u8], eng: &mut Engine, base: usize, from: usize, nl: usize, s: &mut Scratch, lview: chunk_table::LongView<'_>) -> usize {
        let valid = lview.is_valid();
        let mut j = from;
        for x in from..nl {
            let i = eng.long[x] as usize;
            let (a, e) = (eng.ends[i - base] as usize, eng.ends[i - base + 1] as usize);
            let len = e - a;
            if len > chunk_table::MAX_LONG_KEY || !valid {
                let st = s.out.len();
                self.emit_chunk_cold(bytes, a, e, bytes.len(), s);
                eng.keep(i, st, s);
                continue;
            }
            // same key and hash as `chunk_table::pack32_at` and `hash32`
            let t = _mm256_maskz_loadu_epi8(_bzhi_u32(u32::MAX, len as u32), bytes.as_ptr().add(a) as *const _);
            let k = _mm256_or_si256(t, _mm256_load_si256(LEN_TOP.0[len].as_ptr() as *const _));
            let x = _mm_xor_si128(_mm256_castsi256_si128(k), _mm_rolv_epi64(_mm256_extracti128_si256::<1>(k), _mm_set_epi64x(31, 17)));
            let m = _mm_mullo_epi64(x, _mm_set_epi64x(0xBF58_476D_1CE4_E5B9u64 as i64, 0x9E37_79B9_7F4A_7C15u64 as i64));
            let h = (_mm_cvtsi128_si64(m) as u64 ^ (_mm_extract_epi64::<1>(m) as u64).rotate_left(29)).wrapping_mul(0x94D0_49BB_1331_11EB);
            _mm256_storeu_si256(eng.long_key[j].as_mut_ptr() as *mut _, k);
            eng.long_hash[j] = h;
            let p = lview.slot_addr(h);
            eng.long_slot[j] = p;
            chunk_table::prefetch(p as *const u8);
            eng.long[j] = i as u32;
            j += 1;
        }
        j
    }

    /// The listed long chunks.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
    #[inline(never)]
    unsafe fn wide_longs(&self, eng: &mut Engine, nl: usize, s: &mut Scratch, lview: chunk_table::LongView<'_>) {
        let queue = self.x16.is_some() && s.dyn_cache.owned_by(self.uid) && lview.is_current(&self.long_table);
        'chunk: for j in 0..nl {
            let i = eng.long[j] as usize;
            let mut p = eng.long_slot[j];
            let k = _mm256_loadu_si256(eng.long_key[j].as_ptr() as *const _);
            for _ in 0..chunk_table::PROBE_MAX {
                // SAFETY: published state -> key and tokens are final
                let m = std::ptr::read_volatile((p + 60) as *const u32);
                if m == 0 {
                    if queue {
                        eng.cnt[i] = NEW;
                        eng.side[i][0] = j as u32;
                        eng.mark[i / 64] |= 1 << (i % 64);
                        continue 'chunk;
                    }
                    break;
                }
                let d = _mm256_xor_si256(k, std::ptr::read_volatile(p as *const __m256i));
                if _mm256_testz_si256(d, d) != 0 && m >= 2 {
                    if m & 3 != 2 || m >> 2 > 7 {
                        break;
                    }
                    let t = std::ptr::read_volatile((p + 32) as *const __m256i);
                    if m >> 2 <= 3 {
                        _mm_storeu_si128(eng.pay[i].as_mut_ptr() as *mut _, _mm_insert_epi32::<3>(_mm256_castsi256_si128(t), m as i32));
                    } else {
                        _mm256_storeu_si256(eng.side[i].as_mut_ptr() as *mut _, t);
                        eng.cnt[i] = m >> 2;
                        eng.mark[i / 64] |= 1 << (i % 64);
                    }
                    continue 'chunk;
                }
                p += 64;
            }
            let b: [u8; 32] = key_bytes(eng.long_key[j]);
            let st = s.out.len();
            self.emit_long_at(&b, 0, b[31] as usize, 32, eng.long_slot[j], eng.long_hash[j], lview, s);
            eng.keep(i, st, s);
        }
    }

    /// The listed short chunks: another slot, a packed entry, or new.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
    #[inline(never)]
    unsafe fn wide_open(&self, eng: &mut Engine, no: usize, s: &mut Scratch, view: chunk_table::View<'_, 3>) {
        let queue = s.dyn_cache.owned_by(self.uid);
        for j in 0..no {
            let i = eng.open[j] as usize;
            let [lo, hi] = eng.keys[i];
            let (p, m) = view.find_at(lo, hi, eng.slot[i]);
            if m.wrapping_sub(2) & !12 == 0 {
                _mm_storeu_si128(eng.pay[i].as_mut_ptr() as *mut _, std::ptr::read_volatile((p + 16) as *const __m128i));
                continue;
            }
            eng.pay[i][3] = 0;
            if m & 3 == 3 {
                eng.cnt[i] = view.unpack_at(p, m, eng.side[i].as_mut_ptr()) as u32;
                eng.mark[i / 64] |= 1 << (i % 64);
            } else if m == 0 && queue {
                eng.cnt[i] = NEW;
                eng.mark[i / 64] |= 1 << (i % 64);
            } else {
                let b: [u8; 16] = key_bytes([lo, hi]);
                let st = s.out.len();
                self.emit_chunk_cold(&b, 0, b[15] as usize, 16, s);
                eng.keep(i, st, s);
            }
        }
    }

    /// Append the tokens of the texts `0..nt` of the batch to `s.out`, count
    /// them, and queue the new words.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn wide_emit<const OUT: bool>(&self, eng: &mut Engine, nt: usize, s: &mut Scratch, counts: &mut [usize]) {
        let thr = _mm512_set_epi32(i32::MAX, 13, 9, 5, i32::MAX, 13, 9, 5, i32::MAX, 13, 9, 5, i32::MAX, 13, 9, 5);
        let pp = eng.pay.as_ptr();
        let mut i = 0usize;
        for t in 0..nt {
            let ti = eng.texts[t].1;
            let n = eng.texts[t + 1].0 as usize;
            // tokens of this text, without the queued words
            let mut total = 0usize;
            while i < n {
                // whole groups up to the next marked chunk
                let mut w = i / 64;
                let mut m = eng.mark[w] >> (i % 64) << (i % 64);
                while m == 0 && 64 * (w + 1) < n {
                    w += 1;
                    m = eng.mark[w];
                }
                let next = if m != 0 { n.min(64 * w + m.trailing_zeros() as usize & !3) } else { n };
                if OUT {
                    // at most 3 tokens each, 16 written per group
                    s.out.reserve(3 * (next - i) + 16);
                    let base = s.out.as_mut_ptr().add(s.out.len());
                    let mut wp = base;
                    while i < next {
                        let pay = _mm512_loadu_si512(pp.add(i) as *const _);
                        let keep = _mm512_cmpgt_epi32_mask(_mm512_shuffle_epi32::<0xFF>(pay), thr);
                        _mm512_storeu_si512(wp as *mut _, _mm512_maskz_compress_epi32(keep, pay));
                        wp = wp.add(keep.count_ones() as usize);
                        i += 4;
                    }
                    let k = wp.offset_from(base) as usize;
                    total += k;
                    s.out.set_len(s.out.len() + k);
                } else {
                    let mut sum = _mm512_setzero_si512();
                    while i < next {
                        sum = _mm512_add_epi32(sum, _mm512_maskz_srli_epi32::<2>(0x8888, _mm512_loadu_si512(pp.add(i) as *const _)));
                        i += 4;
                    }
                    total += _mm512_reduce_add_epi32(sum) as usize;
                }
                if i == n {
                    break;
                }
                // the group with the marked chunk
                let bits = (eng.mark[i / 64] >> (i % 64)) as u32 & 15;
                eng.mark[i / 64] &= !(15u64 << (i % 64));
                for j in i..i + 4 {
                    let at = s.out.len();
                    if bits >> (j - i) & 1 == 0 {
                        let k = ((*pp.add(j))[3] >> 2) as usize;
                        total += k;
                        if OUT {
                            s.out.reserve(16);
                            _mm_storeu_si128(s.out.as_mut_ptr().add(at) as *mut _, _mm_loadu_si128(pp.add(j) as *const _));
                            s.out.set_len(at + k);
                        }
                    } else if eng.cnt[j] == NEW {
                        let q = &mut eng.q;
                        let k = q.n;
                        let short = eng.keys[j];
                        q.keys[k] = if short[1] != 0 {
                            self.chunk_table.prefetch_h(chunk_table::hash(short[0], short[1]));
                            [short[0], short[1], 0, 0]
                        } else {
                            eng.long_key[eng.side[j][0] as usize]
                        };
                        q.at[k] = at;
                        q.text[k] = ti;
                        q.n = k + 1;
                        if q.n == QCAP {
                            self.novel_flush::<OUT>(q, s, counts);
                        }
                    } else {
                        let k = eng.cnt[j] as usize;
                        total += k;
                        if OUT && k <= 8 {
                            s.out.reserve(16);
                            _mm256_storeu_si256(s.out.as_mut_ptr().add(at) as *mut _, _mm256_loadu_si256(eng.side[j].as_ptr() as *const _));
                            s.out.set_len(at + k);
                        } else if OUT {
                            let o = eng.side[j][0] as usize;
                            s.out.extend_from_slice(&s.side[o..o + k]);
                        }
                    }
                }
                i += 4;
            }
            counts[ti as usize] += total;
        }
        if OUT && eng.q.n != 0 && s.out.len() - eng.q.at[0] > QSPAN {
            self.novel_flush::<OUT>(&mut eng.q, s, counts);
        }
    }

    /// Encode the queued words, store them in the tables and put their tokens
    /// where they belong in `s.out`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
    #[inline(never)]
    unsafe fn novel_flush<const OUT: bool>(&self, q: &mut Novel, s: &mut Scratch, counts: &mut [usize]) {
        let n = std::mem::take(&mut q.n);
        let view = self.learned.view();
        // whole words of the vocabulary first, as in `emit_chunk_fresh` and
        // `process_chunk_impl`
        let mut m = 0usize;
        let mut by_len = [0u8; 34];
        for i in 0..n {
            let k = q.keys[i];
            let len = if k[3] != 0 { k[3] >> 56 } else { k[1] >> 56 } as usize;
            q.len[i] = len as u8;
            if len <= chunk_table::MAX_KEY {
                let h = chunk_table::hash(k[0], k[1]);
                if let Some(t) = self.chunk_table.get_h(k[0], k[1], h) {
                    q.toks[i][0] = t;
                    q.cnt[i] = 1;
                    self.learned.put(k[0], k[1], h, &[t]);
                    continue;
                }
                chunk_table::prefetch_write(view.slot_addr(h) as *const u8);
            } else if self.ignore_merges {
                let b: [u8; 32] = key_bytes(k);
                if let Some(&t) = self.ignore_lookup.as_ref().and_then(|m| m.get(&b[..len])) {
                    q.toks[i][0] = t;
                    q.cnt[i] = 1;
                    self.long_table.put(k, chunk_table::hash32(k), &[t]);
                    continue;
                }
            }
            q.order[m] = i as u8;
            m += 1;
            by_len[1 + len] += 1;
        }
        for i in 1..34 {
            by_len[i] += by_len[i - 1];
        }
        let mut sorted = [0u8; QCAP];
        let ends = by_len;
        for &i in &q.order[..m] {
            let c = &mut by_len[q.len[i as usize] as usize];
            sorted[*c as usize] = i;
            *c += 1;
        }
        q.order = sorted;
        // A few long words would keep a whole group going: they are merged one
        // by one, and so is everything if there is little.
        let short = ends[chunk_table::MAX_KEY + 1] as usize;
        let mut many = if m - short >= LMIN { m } else { short };
        match &self.x16 {
            Some(bt) if many >= QMIN => {
                for (w, &i) in q.order[..many].iter().enumerate() {
                    let k = q.keys[i as usize];
                    q.words.text[0][w] = [k[0], k[1]];
                    q.words.text[1][w] = [k[2], k[3]];
                    q.words.len[w] = q.len[i as usize];
                }
                let groups = many.div_ceil(x16::LANES);
                q.words.len[many..groups * x16::LANES].fill(0);
                self.map.merge_x16(bt, &q.words, groups, &mut q.grid);
                for (w, &i) in q.order[..many].iter().enumerate() {
                    q.cnt[i as usize] = q.grid.take(w, &mut q.toks[i as usize]);
                }
            }
            _ => many = 0,
        }
        let st = s.out.len();
        for &i in &q.order[many..m] {
            let i = i as usize;
            let b: [u8; 32] = key_bytes(q.keys[i]);
            self.process_chunk_impl::<true>(&b[..q.len[i] as usize], s, Merge::Auto);
            let r = &s.out[st..];
            q.toks[i][..r.len()].copy_from_slice(r);
            q.cnt[i] = r.len() as u32;
            s.out.truncate(st);
        }
        for &i in &q.order[..m] {
            let i = i as usize;
            let k = q.keys[i];
            let len = q.len[i] as usize;
            let r = &q.toks[i][..q.cnt[i] as usize];
            let b: [u8; 32] = key_bytes(k);
            if len <= chunk_table::MAX_KEY {
                if !self.learned.put_6(k[0], k[1], chunk_table::hash(k[0], k[1]), r) {
                    s.dyn_cache.put(k[0], k[1], r);
                    let _ = self.spill.put(&b[..len], r);
                }
            } else if !self.long_table.put(k, chunk_table::hash32(k), r) {
                let h = chunk_table::hash_bytes(&b[..len]);
                s.long_cache.put_h(self.uid, &b[..len], h, r);
                let _ = self.spill.put_h(&b[..len], h, r);
            }
        }
        for i in 0..n {
            counts[q.text[i] as usize] += q.cnt[i] as usize;
        }
        if OUT {
            // back to front, so that every stretch between two words moves once
            let mut extra = q.cnt[..n].iter().sum::<u32>() as usize;
            let mut top = s.out.len();
            s.out.reserve(extra + 32);
            s.out.set_len(top + extra);
            let out = s.out.as_mut_ptr();
            for i in (0..n).rev() {
                let (at, c) = (q.at[i], q.cnt[i] as usize);
                move_up(out.add(at), top - at, extra);
                extra -= c;
                let (to, from) = (out.add(at + extra), q.toks[i].as_ptr());
                _mm512_mask_storeu_epi32(to as *mut _, _bzhi_u32(0xFFFF, c.min(16) as u32) as u16, _mm512_load_si512(from as *const _));
                if c > 16 {
                    std::ptr::copy_nonoverlapping(from.add(16), to.add(16), c - 16);
                }
                top = at;
            }
        }
    }
}

/// The batch encoders of `lib.rs`, with the vector pipeline.
impl Tokenizer {
    /// `encode_fast_slice_piped`
    pub(crate) fn encode_fast_slice_wide<const SPECIAL: bool, const OUT: bool>(
        &self,
        items: &[FastItem],
        base_doc: usize,
        s: &mut Scratch,
        doc_counts: &mut [usize],
        bad_bytes: &mut dyn FnMut(usize),
        bad_wide: &mut dyn FnMut(usize),
    ) {
        let need_norm = !self.normalizer.is_identity();
        let has_special = SPECIAL && self.special_ac.is_some();
        let mut utf8 = std::mem::take(&mut s.utf8);
        let mut run = WideRun::new(self, s);
        for (i, it) in items.iter().enumerate() {
            let tag = it.tag();
            if it.len() == 0 {
                continue;
            }
            // `check`: not known to be UTF-8 yet
            let (text, mut check): (&[u8], bool) = if tag >= FAST_WIDE1 {
                utf8.clear();
                if it.append_wide_utf8(&mut utf8).is_err() {
                    bad_wide(base_doc + i);
                    continue;
                }
                (&utf8, false)
            } else {
                // SAFETY: the item's own buffer
                (unsafe { std::slice::from_raw_parts(it.ptr, it.len()) }, tag == FAST_RAW)
            };
            if has_special && tag != FAST_RAW && self.special_prefilter.find_first(text).is_some() {
                run.finish::<OUT>(s, doc_counts);
                let before = s.out.len();
                // SAFETY: not raw bytes, so it comes from a `str`
                self.encode_special_into(unsafe { std::str::from_utf8_unchecked(text) }, s);
                doc_counts[i] += s.out.len() - before;
                if !OUT {
                    s.out.clear();
                }
                run = WideRun::new(self, s);
                continue;
            }
            let mut norm = std::borrow::Cow::Borrowed("");
            if need_norm && tag != FAST_ASCII {
                let t = if check {
                    let Ok(t) = simdutf8::basic::from_utf8(text) else {
                        bad_bytes(base_doc + i);
                        continue;
                    };
                    t
                } else {
                    // SAFETY: as above
                    unsafe { std::str::from_utf8_unchecked(text) }
                };
                check = false;
                norm = self.normalizer.apply(t);
            }
            let text = if need_norm && tag != FAST_ASCII { norm.as_bytes() } else { text };
            if !run.add::<OUT>(text, 0, text.len(), check, i, s, doc_counts) {
                bad_bytes(base_doc + i);
            }
        }
        run.finish::<OUT>(s, doc_counts);
        utf8.clear();
        s.utf8 = utf8;
    }

    /// `encode_items_piped`
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_items_wide<const OUT: bool>(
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
        let mut tally = vec![0usize; items.len()];
        let defer_norm = self.parallel_unicode_norm();
        let mut utf8 = std::mem::take(&mut s.utf8);
        let mut run = WideRun::new(self, s);
        for (i, &(doc, a, b, seg)) in items.iter().enumerate() {
            if let Src::Wide(w) = texts[doc as usize] {
                utf8.clear();
                if w.append_utf8(a, b, &mut utf8).is_err() {
                    bad_wide(doc);
                    continue;
                }
                let stop = utf8.len();
                // Newline cuts need a letter for GPT-2 whitespace look-ahead.
                // At a block_cut, terminate the alphanumeric with a space.
                if seg && b < w.len && stop != 0 {
                    utf8.push(if utf8.last() == Some(&b'\n') { b'a' } else { b' ' });
                }
                run.add_any::<OUT>(&utf8, 0, stop, false, i, s, &mut tally);
                continue;
            }
            let d: &[u8] = &norm[doc as usize];
            let (start, stop) = if seg { (a, b) } else { (0, d.len()) };
            let mut check = !trusted[doc as usize];
            if defer_norm {
                if check && simdutf8::basic::from_utf8(&d[start..stop]).is_err() {
                    bad_bytes(doc);
                    continue;
                }
                check = false;
                // SAFETY: `trusted` or validated above; `split_points` cuts at
                // ASCII characters
                let sub = unsafe { std::str::from_utf8_unchecked(&d[start..stop]) };
                if let std::borrow::Cow::Owned(n) = self.normalizer.apply(sub) {
                    let mut n = n.into_bytes();
                    let end = n.len();
                    if seg && stop < d.len() {
                        // each cut is before an ASCII byte
                        n.push(d[stop]);
                    }
                    run.add_any::<OUT>(&n, 0, end, false, i, s, &mut tally);
                    continue;
                }
            }
            if !run.add_any::<OUT>(d, start, stop, check, i, s, &mut tally) {
                bad_bytes(doc);
            }
        }
        run.finish::<OUT>(s, &mut tally);
        for (c, t) in counts.iter_mut().zip(tally) {
            *c += t as u32;
        }
        utf8.clear();
        s.utf8 = utf8;
    }

    /// `encode_sep_macro`
    pub(crate) fn encode_sep_wide<const OUT: bool>(&self, chunk: &[u8], sep: &[u8], finder: &memchr::memmem::Finder<'_>, trusted: bool, s: &mut Scratch, doc_counts: &mut Vec<usize>) -> Option<usize> {
        let mut bad = None;
        let mut run = WideRun::new(self, s);
        let mut p = 0usize;
        loop {
            let m = if let [b] = sep { memchr::memchr(*b, &chunk[p..]) } else { finder.find(&chunk[p..]) };
            let end = m.map_or(chunk.len(), |r| p + r);
            let i = doc_counts.len();
            doc_counts.push(0);
            let doc = &chunk[p..end];
            if !run.add_any::<OUT>(doc, 0, doc.len(), !trusted, i, s, doc_counts) && bad.is_none() {
                bad = Some(i);
            }
            if m.is_none() {
                break;
            }
            p = end + sep.len();
        }
        run.finish::<OUT>(s, doc_counts);
        bad
    }
}

impl WideRun<'_> {
    /// [`Self::add`] for texts of any size.
    #[inline]
    fn add_any<const OUT: bool>(&mut self, bytes: &[u8], start: usize, stop: usize, check: bool, ti: usize, s: &mut Scratch, counts: &mut [usize]) -> bool {
        if bytes.len() <= u32::MAX as usize {
            return self.add::<OUT>(bytes, start, stop, check, ti, s, counts);
        }
        if check && simdutf8::basic::from_utf8(&bytes[start..stop]).is_err() {
            return false;
        }
        // chunk ends do not fit 32 bits: the scalar path, behind everything
        // that is still waiting
        self.settle::<OUT>(s, counts);
        let before = s.out.len();
        self.t.encode_range(bytes, start, stop, s);
        counts[ti] += s.out.len() - before;
        if !OUT {
            s.out.truncate(before);
        }
        true
    }
}

/// Move `n` words at `p` up by `by` words (the ranges may overlap).
///
/// # Safety
/// `n + by` words from `p` are writable, 16 words from `p` readable.
#[inline]
#[target_feature(enable = "avx512f,bmi2")]
unsafe fn move_up(p: *mut u32, mut n: usize, by: usize) {
    while n >= 16 {
        n -= 16;
        _mm512_storeu_si512(p.add(by + n) as *mut _, _mm512_loadu_si512(p.add(n) as *const _));
    }
    let v = _mm512_loadu_si512(p as *const _);
    _mm512_mask_storeu_epi32(p.add(by) as *mut _, _bzhi_u32(0xFFFF, n as u32) as u16, v);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Many texts in one run, against each text on its own in the pipeline
    /// that this one replaces: tokens, counts, and which texts are not UTF-8.
    /// `TUETOKEN_TOKENIZERS=a.json,b.json cargo test --release wide_run`
    #[test]
    fn wide_run_matches_single_texts() {
        let Ok(paths) = std::env::var("TUETOKEN_TOKENIZERS") else {
            eprintln!("wide_run_matches_single_texts: TUETOKEN_TOKENIZERS not set, skipping");
            return;
        };
        if !Tokenizer::avx512_ok() {
            return;
        }
        const PIECES: &[&str] = &[
            " the", " of", "ing", " Internationalization", "XMLHttpRequest", "getElementById", " a", "'ll", "'S", " 2024", "1234567", ".", ",", "\n", "\n\n", "  ", "\t", " \n ",
            "Донаудампфшифф", " привет", " мир", "ь", "中文分词", "的", "，", "漢字かな", "カタカナ", " العربية", "كتاب", " हिन्दी", "한국어", "é", "ß", "🙂", "👩\u{200d}👩", "\u{301}", "\u{3000}",
            " Rechtsschutzversicherungsgesellschaften", " zzxqj", "qwpoeiruty", "//", "->", "_x", "\"", " (", ")", "\r\n", "\0",
        ];
        let mut seed = 99u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for path in paths.split(',') {
            let (t, plain) = (Tokenizer::new(path).unwrap(), Tokenizer::new(path).unwrap());
            if !t.items_pipe_ok() || !t.is_byte_level {
                eprintln!("{path}: skipped (not plain byte-level)");
                continue;
            }
            let (mut s, mut one) = (Scratch::default(), Scratch::default());
            s.dyn_cache.claim(t.uid);
            one.dyn_cache.claim(plain.uid);
            for round in 0..300 {
                let from = next(PIECES.len());
                let kinds = 1 + next(PIECES.len());
                let texts: Vec<Vec<u8>> = (0..1 + next(120))
                    .map(|_| {
                        let max = [3, 40, 200, 3000][next(4)];
                        let (len, mut b) = (next(max), Vec::new());
                        while b.len() < len {
                            b.extend_from_slice(PIECES[(from + next(kinds)) % PIECES.len()].as_bytes());
                            if next(9) == 0 {
                                b.extend((0..1 + next(28)).map(|_| b'a' + next(26) as u8));
                            }
                        }
                        if round % 5 == 4 && next(8) == 0 && !b.is_empty() {
                            let at = next(b.len());
                            b[at] = [0xFF, 0x80, 0xC3, 0xE4][next(4)];
                        }
                        b
                    })
                    .collect();
                let mut want: Vec<Option<Vec<u32>>> = Vec::new();
                perf::NO_WIDE.store(true, std::sync::atomic::Ordering::Relaxed);
                for b in &texts {
                    one.out.clear();
                    want.push(std::str::from_utf8(b).is_ok().then(|| {
                        plain.encode_range(b, 0, b.len(), &mut one);
                        one.out.clone()
                    }));
                }
                perf::NO_WIDE.store(false, std::sync::atomic::Ordering::Relaxed);
                for pass in 0..2 {
                    let (mut n, mut n2) = (vec![0usize; texts.len()], vec![0usize; texts.len()]);
                    s.out.clear();
                    let mut run = WideRun::new(&t, &mut s);
                    let ok: Vec<bool> = texts.iter().enumerate().map(|(i, b)| b.is_empty() || run.add::<true>(b, 0, b.len(), true, i, &mut s, &mut n)).collect();
                    run.finish::<true>(&mut s, &mut n);
                    let (got, mut at) = (std::mem::take(&mut s.out), 0);
                    for (i, w) in want.iter().enumerate() {
                        assert_eq!(ok[i], w.is_some(), "{path} round {round} pass {pass} text {i}: UTF-8 or not");
                        let w = w.as_deref().unwrap_or(&[]);
                        if ok[i] {
                            assert_eq!(&got[at..at + n[i]], w, "{path} round {round} pass {pass} text {i}: {:?}", String::from_utf8_lossy(&texts[i]));
                        }
                        at += n[i];
                    }
                    assert_eq!(at, got.len());
                    // the same without output
                    let mut run = WideRun::new(&t, &mut s);
                    for (i, b) in texts.iter().enumerate().filter(|(_, b)| !b.is_empty()) {
                        run.add::<false>(b, 0, b.len(), true, i, &mut s, &mut n2);
                    }
                    run.finish::<false>(&mut s, &mut n2);
                    for i in (0..texts.len()).filter(|&i| ok[i]) {
                        assert_eq!(n[i], n2[i], "{path} round {round} text {i}: count");
                    }
                }
            }
        }
    }
}
