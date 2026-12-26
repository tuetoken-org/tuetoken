//! 512-byte window pre-tokenizer (x86-64: AVX-512 VBMI + VBMI2 + GFNI).
//!
//! The block scanner (`blockscan.rs`) turns 64 bytes at a time into 64-bit
//! class masks in general registers and carries state from block to block.
//! Here a whole window of 512 bytes is bit-sliced: one table lookup gives
//! every byte its class byte, an 8x8 bit transpose per qword plus three
//! rounds of shuffles turn 512 class bytes into eight 512-bit planes (one per
//! class), and the grammar rules run on the planes with ternary logic.
//!
//! No state is carried: every window begins at a known chunk start, where the
//! grammar has no memory. Starts are trusted up to a `cut` before the window
//! end (whitespace runs and contractions need to see what follows them), and
//! the next window begins at the last trusted start.
use crate::cut::PairCuts;
use crate::pretok::Pretok;
use std::arch::x86_64::*;

type V = __m512i;

#[repr(align(64))]
struct A64<T>(T);

const C_L: u8 = 1;
const C_U: u8 = 2;
const C_D: u8 = 4;
const C_SP: u8 = 8;
const C_NL: u8 = 16;
const C_WS: u8 = 32;
const C_Q: u8 = 64;
const C_SL: u8 = 128;

/// Class byte of every ASCII character.
static CLASS: A64<[u8; 128]> = {
    let mut t = [0u8; 128];
    let mut c = 0usize;
    while c < 128 {
        let b = c as u8;
        let mut m = 0u8;
        if b.is_ascii_alphabetic() { m |= C_L; }
        if b.is_ascii_uppercase() { m |= C_U; }
        if b.is_ascii_digit() { m |= C_D; }
        if b == b' ' { m |= C_SP; }
        if b == b'\n' || b == b'\r' { m |= C_NL; }
        if b == b' ' || (b >= 9 && b <= 13) { m |= C_WS; }
        if b == b'\'' { m |= C_Q; }
        if b == b'/' { m |= C_SL; }
        t[c] = m;
        c += 1;
    }
    A64(t)
};

/// Byte gather of planes `J0..J0 + 4` from two transposed vectors.
const fn gather(j0: usize) -> [u8; 64] {
    let mut t = [0u8; 64];
    let (mut j, mut i) = (0, 0);
    while j < 4 {
        let mut s = 0;
        while s < 2 {
            let mut q = 0;
            while q < 8 {
                t[i] = (s * 64 + q * 8 + j0 + j) as u8;
                i += 1;
                q += 1;
            }
            s += 1;
        }
        j += 1;
    }
    t
}
static GATHER_LO: A64<[u8; 64]> = A64(gather(0));
static GATHER_HI: A64<[u8; 64]> = A64(gather(4));
static RAMP: A64<[u8; 64]> = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 { t[i] = i as u8; i += 1; }
    A64(t)
};

#[inline(always)]
unsafe fn lda(p: *const u8) -> V {
    _mm512_load_si512(p as *const _)
}

/// 8 vectors of bytes -> 8 bit planes: bit `i` of plane `j` = bit `j` of byte `i`.
#[inline(always)]
unsafe fn planes(c: [V; 8]) -> [V; 8] {
    let rev = _mm512_broadcast_i32x4(_mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8));
    let id = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);
    let (il, ih) = (lda(GATHER_LO.0.as_ptr()), lda(GATHER_HI.0.as_ptr()));
    macro_rules! tr { ($x:expr) => { _mm512_gf2p8affine_epi64_epi8::<0>(id, _mm512_shuffle_epi8($x, rev)) }; }
    let t = [tr!(c[0]), tr!(c[1]), tr!(c[2]), tr!(c[3]), tr!(c[4]), tr!(c[5]), tr!(c[6]), tr!(c[7])];
    let a0 = _mm512_permutex2var_epi8(t[0], il, t[1]);
    let a1 = _mm512_permutex2var_epi8(t[2], il, t[3]);
    let a2 = _mm512_permutex2var_epi8(t[4], il, t[5]);
    let a3 = _mm512_permutex2var_epi8(t[6], il, t[7]);
    let b0 = _mm512_permutex2var_epi8(t[0], ih, t[1]);
    let b1 = _mm512_permutex2var_epi8(t[2], ih, t[3]);
    let b2 = _mm512_permutex2var_epi8(t[4], ih, t[5]);
    let b3 = _mm512_permutex2var_epi8(t[6], ih, t[7]);
    macro_rules! four { ($a:expr, $b:expr, $c:expr, $d:expr) => {{
        let x = _mm512_shuffle_i64x2::<0x44>($a, $b);
        let y = _mm512_shuffle_i64x2::<0x44>($c, $d);
        let z = _mm512_shuffle_i64x2::<0xEE>($a, $b);
        let w = _mm512_shuffle_i64x2::<0xEE>($c, $d);
        (_mm512_shuffle_i64x2::<0x88>(x, y), _mm512_shuffle_i64x2::<0xDD>(x, y), _mm512_shuffle_i64x2::<0x88>(z, w), _mm512_shuffle_i64x2::<0xDD>(z, w))
    }}; }
    let (p0, p1, p2, p3) = four!(a0, a1, a2, a3);
    let (p4, p5, p6, p7) = four!(b0, b1, b2, b3);
    [p0, p1, p2, p3, p4, p5, p6, p7]
}

/// `x` moved up by one qword (the low neighbour of every lane).
#[inline(always)]
unsafe fn below(x: V) -> V {
    _mm512_alignr_epi64::<7>(x, _mm512_setzero_si512())
}
/// 512-bit shifts: `shl!(x, n)`: bit i = bit i - n of x (0 < n < 64).
macro_rules! shl { ($x:expr, $n:literal) => {{ let x = $x; _mm512_shldi_epi64::<$n>(x, below(x)) }}; }
#[inline(always)]
unsafe fn shr1(x: V) -> V {
    _mm512_shrdi_epi64::<1>(x, _mm512_alignr_epi64::<1>(_mm512_setzero_si512(), x))
}
#[inline(always)]
unsafe fn any(x: V) -> bool {
    _mm512_test_epi64_mask(x, x) != 0
}
/// 512-bit addition: lane sums, then the carries of all lanes resolved with
/// one 8-bit addition (generate / propagate).
#[inline(always)]
unsafe fn add512(a: V, b: V) -> V {
    let ones = _mm512_set1_epi64(-1);
    let s = _mm512_add_epi64(a, b);
    let g = _mm512_cmplt_epu64_mask(s, a) as u32;
    let p = _mm512_cmpeq_epi64_mask(s, ones) as u32;
    let c = ((g << 1) + p) ^ p;
    _mm512_mask_sub_epi64(s, c as u8, s, ones)
}
/// Bits of `m` reachable upward from `seed` (a subset of `m`) inside runs of `m`.
#[inline(always)]
unsafe fn smear(m: V, seed: V) -> V {
    // (m ^ (m + seed)) & m, plus the seeds themselves when several share a run
    let s = add512(m, seed);
    _mm512_ternarylogic_epi64::<{ T_SMEAR }>(m, s, seed)
}
const A: i32 = 0xF0;
const B: i32 = 0xCC;
const C: i32 = 0xAA;
const T_SMEAR: i32 = (A & !B | C) & 0xFF;

macro_rules! tl { ($e:expr, $a:expr, $b:expr, $c:expr) => { _mm512_ternarylogic_epi64::<{ ($e) & 0xFF }>($a, $b, $c) }; }

#[derive(Clone, Copy)]
struct Pl {
    l: V,
    u: V,
    /// letters an uppercase letter may follow in the same chunk
    uu: V,
    /// caseless letters and marks (camel grammar only)
    x: V,
    d: V,
    sp: V,
    nl: V,
    ws: V,
    q: V,
    sl: V,
    cont: V,
}

#[inline(always)]
unsafe fn words(x: V) -> [u64; 8] {
    std::mem::transmute(x)
}

// Class bytes of non-ASCII characters, in combinations no ASCII byte has. The
// lead byte carries the class; two- and three-byte characters only.
/// letter that is neither upper- nor lowercase (or both: `\p{Lm}\p{Lo}`)
const N_CASELESS: u8 = C_L | C_D;
/// combining mark where the grammar counts marks as letters
const N_MARK: u8 = C_L | C_D | C_Q;
const N_SYMBOL: u8 = C_SL | C_Q;
const N_CONT: u8 = C_SP | C_NL;
/// everything else (digits, whitespace, titlecase, rows without a table)
const N_OPEN: u8 = C_SL | C_SP;

/// Rows with tables: (group, lead byte of a three-byte character or 0, first
/// of two consecutive values of the byte before the last one).
const ROWS: [(u32, u8, u8); 11] = [
    (0, 0, 0xC2),
    (1, 0, 0xC4),
    (1, 0, 0xCE),
    (1, 0, 0xD6),
    (2, 0, 0xD0),
    (3, 0, 0xD8),
    (3, 0, 0xDA),
    (4, 0xE2, 0x80),
    (5, 0xE3, 0x80),
    (5, 0xE3, 0x82),
    (6, 0xEF, 0xBC),
];
/// group of the leads whose characters are all caseless letters
const G_IDEO: u32 = 7;
/// lead byte (- C0) -> bit of its group
static GROUP: A64<[u8; 64]> = {
    let mut t = [0u8; 64];
    let mut r = 0;
    while r < ROWS.len() {
        let (g, lead, first) = ROWS[r];
        if lead == 0 {
            t[first as usize - 0xC0] |= 1 << g;
            t[first as usize - 0xBF] |= 1 << g;
        } else {
            t[lead as usize - 0xC0] |= 1 << g;
        }
        r += 1;
    }
    let mut l = 0xE4;
    while l <= 0xEC {
        if l != 0xEA {
            t[l - 0xC0] |= 1 << G_IDEO;
        }
        l += 1;
    }
    A64(t)
};

/// class bytes by row pair, for one grammar
type NaRows = A64<[[u8; 128]; ROWS.len()]>;

fn na_class(camel: bool, cp: u32) -> u8 {
    match (crate::unicode::classify_fine(cp), camel) {
        (b'U', true) if crate::unicode::is_upper(cp) => C_L | C_U,
        (b'U', true) => N_OPEN,
        (b'l', true) => C_L,
        (b'L', true) => N_CASELESS,
        (b'm', true) => N_MARK,
        (b'U' | b'l' | b'L', false) => C_L,
        (b'm' | b'O', _) => match crate::unicode::classify(cp) {
            b'L' => C_L,
            b'O' => N_SYMBOL,
            _ => N_OPEN,
        },
        _ => N_OPEN,
    }
}

fn na_rows(camel: bool) -> &'static NaRows {
    use std::sync::OnceLock;
    static T: [OnceLock<Box<NaRows>>; 2] = [OnceLock::new(), OnceLock::new()];
    T[camel as usize].get_or_init(|| {
        let mut t = Box::new(A64([[0u8; 128]; ROWS.len()]));
        for (r, &(_, lead, first)) in ROWS.iter().enumerate() {
            for i in 0..128u32 {
                let hi = first as u32 + (i >> 6);
                let cp = if lead == 0 { (hi & 0x1F) << 6 | (i & 63) } else { (lead as u32 & 15) << 12 | (hi & 63) << 6 | (i & 63) };
                t.0[r][i as usize] = na_class(camel, cp);
            }
        }
        t
    })
}

/// `window` for text with non-ASCII bytes; `p[..514]` readable. Also returns
/// a position in the last 64 bytes where a chunk certainly begins (0: none):
/// the character before it is a letter or digit, the one at it neither, nor a
/// quote. Sets `cu` to the cut points if there may be any.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn window_na<const CAMEL: bool, const K: u32>(p: *const u8, cx: &mut Cx, cu: &mut [u64; 8]) -> ([u64; 8], usize, usize, usize) {
    cx.na = true;
    let zero = _mm512_setzero_si512();
    let s8 = |x: u8| _mm512_set1_epi8(x as i8);
    let (t0, t1) = (lda(CLASS.0.as_ptr()), lda(CLASS.0.as_ptr().add(64)));
    let gmap = lda(GROUP.0.as_ptr());
    let (mut c, mut v, mut n1, mut ix) = ([zero; 8], [zero; 8], [zero; 8], [zero; 8]);
    let mut groups = zero;
    for j in 0..8 {
        let q = p.add(64 * j);
        let x = _mm512_loadu_si512(q as *const _);
        let a = _mm512_loadu_si512(q.add(1) as *const _);
        let b = _mm512_loadu_si512(q.add(2) as *const _);
        let lead = _mm512_cmpge_epu8_mask(x, s8(0xC0));
        let three = _mm512_cmpge_epu8_mask(x, s8(0xE0));
        let y = _mm512_permutex2var_epi8(t0, x, t1);
        let y = _mm512_mask_mov_epi8(y, _mm512_movepi8_mask(x), s8(N_CONT));
        c[j] = _mm512_mask_mov_epi8(y, lead, s8(N_OPEN));
        // place in a row pair: six bits of the last byte, one of the byte before
        let last = _mm512_mask_mov_epi8(a, three, b);
        let prev = _mm512_mask_mov_epi8(x, three, a);
        ix[j] = tl!((A & B) | (C & !B), _mm512_slli_epi16::<6>(prev), s8(0x40), last);
        groups = _mm512_or_si512(groups, _mm512_maskz_permutexvar_epi8(lead, x, gmap));
        v[j] = x;
        n1[j] = a;
    }
    let g = _mm256_or_si256(_mm512_castsi512_si256(groups), _mm512_extracti64x4_epi64::<1>(groups));
    let g = _mm_or_si128(_mm256_castsi256_si128(g), _mm256_extracti128_si256::<1>(g));
    let g = (_mm_cvtsi128_si64(g) | _mm_extract_epi64::<1>(g)) as u64;
    let g = g | g >> 32;
    let g = g | g >> 16;
    let g = (g | g >> 8) as u32 & 0xFF;
    let rows = na_rows(CAMEL);
    for (r, &(gr, lead, first)) in ROWS.iter().enumerate() {
        if g >> gr & 1 == 0 {
            continue;
        }
        let (r0, r1) = (lda(rows.0[r].as_ptr()), lda(rows.0[r].as_ptr().add(64)));
        for j in 0..8 {
            let m = if lead == 0 {
                _mm512_testn_epi8_mask(_mm512_xor_si512(v[j], s8(first)), s8(0xFE))
            } else {
                _mm512_mask_testn_epi8_mask(_mm512_cmpeq_epi8_mask(v[j], s8(lead)), _mm512_xor_si512(n1[j], s8(first)), s8(0xFE))
            };
            c[j] = _mm512_mask_mov_epi8(c[j], m, _mm512_permutex2var_epi8(r0, ix[j], r1));
        }
    }
    if g >> G_IDEO & 1 != 0 {
        for j in 0..8 {
            // E4..E9, EB, EC except E4 B7 (symbols) and E9 BF (partly unassigned)
            let m = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v[j], s8(0xE4)), s8(5)) | _mm512_cmple_epu8_mask(_mm512_sub_epi8(v[j], s8(0xEB)), s8(1));
            let not = _mm512_mask_cmpeq_epi8_mask(_mm512_cmpeq_epi8_mask(v[j], s8(0xE4)), n1[j], s8(0xB7))
                | _mm512_mask_cmpeq_epi8_mask(_mm512_cmpeq_epi8_mask(v[j], s8(0xE9)), n1[j], s8(0xBF));
            c[j] = _mm512_mask_mov_epi8(c[j], m & !not, s8(if CAMEL { N_CASELESS } else { C_L }));
        }
    }
    if g & (1 << G_IDEO | 1 << 5) != 0 {
        match cx.cuts {
            Some(t) => pair_cuts(p, t, cu),
            None => cx.cjk += 1,
        }
    }
    // a certain chunk start in the last block
    let sync = {
        let (x, y) = (v[7], c[7]);
        let na = _mm512_movepi8_mask(x);
        let three = _mm512_cmpge_epu8_mask(x, s8(0xE0));
        let word = _mm512_test_epi8_mask(y, s8(C_L | C_D));
        let quote = _mm512_test_epi8_mask(y, s8(C_Q));
        let sym = _mm512_cmpeq_epi8_mask(y, s8(N_SYMBOL));
        let after = (word & !na) << 1 | (word & na & !three) << 2 | (word & three) << 3;
        let m = after & (!(word | quote | na) | sym);
        if m == 0 { 0 } else { 448 + 63 - m.leading_zeros() as usize }
    };
    let [l, u, d, sp, nl, ws, q, sl] = planes(c);
    let cont = _mm512_and_si512(sp, nl);
    let open = _mm512_and_si512(sl, sp);
    let x = _mm512_and_si512(l, d);
    let mark = _mm512_and_si512(l, q);
    // every byte of a character gets its class
    macro_rules! fill { ($x:expr) => {{
        let x = $x;
        let x = tl!(A | (B & C), x, shl!(x, 1), cont);
        tl!(A | (B & C), x, shl!(x, 1), cont)
    }}; }
    let mut pl = Pl {
        l: fill!(l),
        u: zero,
        uu: zero,
        x: zero,
        d: _mm512_andnot_si512(l, d),
        sp: tl!(A & !B & !C, sp, nl, sl),
        nl: _mm512_andnot_si512(sp, nl),
        ws,
        q: tl!(A & !B & !C, q, sl, l),
        sl: tl!(A & !B & !C, sl, sp, q),
        cont,
    };
    let mut bad = open;
    let mut turn = zero;
    if CAMEL {
        pl.u = fill!(u);
        pl.uu = pl.u;
        if any(x) {
            // a caseless letter leaves the case of the run as it was
            let x = fill!(x);
            let lower = tl!(A & !B & !C, pl.l, pl.u, x);
            let seed = _mm512_and_si512(x, shl!(lower, 1));
            let after_lower = if any(seed) { smear(x, seed) } else { zero };
            pl.uu = tl!(A | (B & !C), pl.u, x, after_lower);
            pl.x = x;
            turn = _mm512_and_si512(pl.u, shl!(_mm512_andnot_si512(after_lower, x), 1));
            // a mark can also go on a run of symbols
            let sym = tl!(!A & !B & !C, pl.l, pl.d, pl.ws);
            bad = tl!(A | (B & C), bad, mark, shl!(sym, 1));
        }
    }
    let mut cut = 512;
    let b = words(bad);
    for (i, w) in b.iter().enumerate() {
        if *w != 0 {
            cut = 64 * i + w.trailing_zeros() as usize;
            break;
        }
    }
    let (mut st, cut, mut open) = rules::<CAMEL, K, true>(p, &pl, cut);
    if any(turn) {
        open = open.min(upper_after_caseless(turn, pl.u, pl.l, cut, &mut st));
    }
    (st, cut, open, sync)
}

/// Uppercase letters after a caseless one (`turn`: the first of each run) stay
/// in its chunk when any other letter follows them, else they begin a new one.
/// Returns the start of a run that reaches `cut` (512: none).
#[inline(always)]
unsafe fn upper_after_caseless(turn: V, u: V, l: V, cut: usize, st: &mut [u64; 8]) -> usize {
    let (turn, u, l) = (words(turn), words(u), words(l));
    for i in 0..8 {
        let mut w = turn[i];
        while w != 0 {
            let s = 64 * i + w.trailing_zeros() as usize;
            w &= w - 1;
            let mut e = s;
            loop {
                let r = !u[e / 64] >> (e % 64);
                if r != 0 {
                    e += r.trailing_zeros() as usize;
                    break;
                }
                e = (e / 64 + 1) * 64;
                if e == 512 {
                    return s;
                }
            }
            if e >= cut {
                return s;
            }
            if l[e / 64] >> (e % 64) & 1 == 0 {
                st[s / 64] |= 1u64 << (s % 64);
            }
        }
    }
    512
}

/// Whitespace-only stretches between newlines (`"\n  \n"`): the chunk goes on
/// to the last newline, so the start after the first one is dropped.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn drop_inner_nl_starts(n: V, c: V, nl: V, starts: &mut V) {
    // land = first position after the blank run that begins at each c; a run
    // is dropped when that position is a newline. Walk the runs one by one.
    let (n, c, nl) = (words(n), words(c), words(nl));
    let mut st = words(*starts);
    for i in 0..8 {
        let mut w = c[i];
        while w != 0 {
            let b = 64 * i + w.trailing_zeros() as usize;
            w &= w - 1;
            let mut e = b;
            while e < 512 {
                let r = !n[e / 64] >> (e % 64);
                if r != 0 {
                    e += r.trailing_zeros() as usize;
                    break;
                }
                e = (e / 64 + 1) * 64;
            }
            if e < 512 && nl[e / 64] >> (e % 64) & 1 == 1 {
                st[b / 64] &= !(1u64 << (b % 64));
            }
        }
    }
    *starts = std::mem::transmute::<[u64; 8], V>(st);
}

/// Length of the contraction (`'s 't 'm 'd 'll 've 're`, any case) whose quote
/// is at `p`; 0 if none. `p[1]`, `p[2]` readable.
#[inline(always)]
unsafe fn contraction(p: *const u8) -> usize {
    let a = *p.add(1) | 0x20;
    let b = *p.add(2) | 0x20;
    // `| 0x20` maps a few non-letters onto others, never onto a letter
    let one = (a == b's') | (a == b't') | (a == b'm') | (a == b'd');
    let two = ((a == b'l') & (b == b'l')) | (((a == b'v') | (a == b'r')) & (b == b'e'));
    if one { 2 } else if two { 3 } else { 0 }
}

/// Chunk starts of the 512 bytes at `p`, where a chunk is known to begin at
/// `p`. Returns the start bits, the first byte that is not resolved (512:
/// none), the first quote left open by the window end (512: none) and a
/// certain start in the last 64 bytes (0: none). `p[..514]` readable.
#[inline(always)]
unsafe fn window<const CAMEL: bool, const K: u32>(p: *const u8, cx: &mut Cx, cu: &mut [u64; 8]) -> ([u64; 8], usize, usize, usize) {
    let v = [
        _mm512_loadu_si512(p as *const _), _mm512_loadu_si512(p.add(64) as *const _),
        _mm512_loadu_si512(p.add(128) as *const _), _mm512_loadu_si512(p.add(192) as *const _),
        _mm512_loadu_si512(p.add(256) as *const _), _mm512_loadu_si512(p.add(320) as *const _),
        _mm512_loadu_si512(p.add(384) as *const _), _mm512_loadu_si512(p.add(448) as *const _),
    ];
    let hi = tl!(A | B | C, tl!(A | B | C, v[0], v[1], v[2]), tl!(A | B | C, v[3], v[4], v[5]), _mm512_or_si512(v[6], v[7]));
    if _mm512_movepi8_mask(hi) != 0 {
        return window_na::<CAMEL, K>(p, cx, cu);
    }
    let (t0, t1) = (lda(CLASS.0.as_ptr()), lda(CLASS.0.as_ptr().add(64)));
    macro_rules! cl { ($i:literal) => { _mm512_permutex2var_epi8(t0, v[$i], t1) }; }
    let last = cl!(7);
    let c = planes([cl!(0), cl!(1), cl!(2), cl!(3), cl!(4), cl!(5), cl!(6), last]);
    let pl = Pl { l: c[0], u: c[1], uu: c[1], x: _mm512_setzero_si512(), d: c[2], sp: c[3], nl: c[4], ws: c[5], q: c[6], sl: c[7], cont: _mm512_setzero_si512() };
    // found from the class bytes alone, so that the next window does not wait
    // for the rules
    let word = _mm512_test_epi8_mask(last, _mm512_set1_epi8((C_L | C_D) as i8));
    let quote = _mm512_test_epi8_mask(last, _mm512_set1_epi8(C_Q as i8));
    let m = word << 1 & !(word | quote);
    let sync = if m == 0 { 0 } else { 448 + 63 - m.leading_zeros() as usize };
    let (st, cut, q_open) = rules::<CAMEL, K, false>(p, &pl, 512);
    (st, cut, q_open, sync)
}

#[inline(always)]
unsafe fn rules<const CAMEL: bool, const K: u32, const NA: bool>(p: *const u8, m: &Pl, cut: usize) -> ([u64; 8], usize, usize) {
    let first = _mm512_zextsi128_si512(_mm_cvtsi32_si128(1));
    let o = tl!(!A & !B & !C, m.l, m.d, m.ws);
    let l1 = shl!(m.l, 1);
    let d1 = shl!(m.d, 1);
    let sp1 = shl!(m.sp, 1);
    let nl1 = shl!(m.nl, 1);
    let ws1 = _mm512_or_si512(shl!(m.ws, 1), first); // no symbol before the window
    let o1 = tl!(!A & !B & !C, l1, d1, ws1);
    // newlines right after a symbol belong to its chunk
    let abs = smear(m.nl, _mm512_and_si512(m.nl, o1));
    let abs1 = shl!(abs, 1);
    // whitespace: n = blanks other than newlines; r = newlines not absorbed
    let n = _mm512_andnot_si512(m.nl, m.ws);
    let wsr = shr1(m.ws);
    // a newline starts a chunk unless whitespace (not absorbed) precedes it
    let ws1x = _mm512_andnot_si512(abs1, _mm512_andnot_si512(first, ws1));
    let nstart = tl!(A & !B & !C, m.nl, abs, ws1x);
    // a blank starts a chunk when no blank precedes it, or when it is the last
    // of its run (kept back for what follows)
    let n1 = _mm512_andnot_si512(nl1, ws1);
    let bstart = tl!(A & !(B & C), n, n1, wsr);
    let c = tl!(A & B & !C, n, nl1, abs1); // first blank after a newline
    // symbols
    let mut ostart = _mm512_andnot_si512(sp1, _mm512_andnot_si512(o1, o));
    if CAMEL {
        // `[\r\n/]*`: slashes after absorbed newlines are absorbed too
        let seed = _mm512_and_si512(m.sl, abs1);
        if any(seed) {
            let abs_sl = smear(m.sl, seed);
            ostart = _mm512_andnot_si512(abs_sl, ostart);
            ostart = tl!(A | (B & !C), ostart, _mm512_and_si512(o, shl!(abs_sl, 1)), m.sl);
        }
    }
    // digits: every run start, then every K
    let mut dstart = _mm512_andnot_si512(d1, m.d);
    if K == 1 {
        dstart = m.d;
    } else if K == 3 {
        let dd = tl!(A & B & C, m.d, d1, shl!(m.d, 2));
        let mut e = _mm512_and_si512(shl!(dstart, 3), dd);
        while any(e) {
            dstart = _mm512_or_si512(dstart, e);
            e = _mm512_and_si512(shl!(e, 3), dd);
        }
    }
    // letters
    let mut os1 = shl!(ostart, 1);
    if NA {
        // the chunk-start property holds for every byte of a character
        let oc = tl!(A | (B & C), ostart, os1, m.cont);
        os1 = shl!(oc, 1);
        let oc = tl!(A | (B & C), oc, os1, m.cont);
        os1 = shl!(oc, 1);
    }
    let mut lx = tl!(A | (B & !C), _mm512_or_si512(d1, nl1), o1, os1);
    if CAMEL {
        let u1 = shl!(m.uu, 1);
        lx = tl!(A | (B & C), lx, m.u, _mm512_andnot_si512(u1, l1));
    }
    let mut starts = tl!(A | B | C, ostart, dstart, nstart);
    starts = tl!(A | B | (C & 0), starts, bstart, lx);
    starts = tl!(A | (B & C), starts, m.l, lx);
    if any(c) && any(_mm512_and_si512(n, shr1(m.nl))) {
        drop_inner_nl_starts(n, c, m.nl, &mut starts);
    }
    let mut st = words(starts);
    let qs = _mm512_and_si512(m.q, if CAMEL { l1 } else { ostart });
    let mut q_open = 512;
    if any(qs) {
        q_open = contractions::<CAMEL>(p, qs, if NA { words(m.x) } else { [0; 8] }, &mut st);
    }
    (st, cut, q_open)
}

/// Apply the contractions whose quotes are `qs` to the start bits. Returns
/// a position below which the starts are exact (512: all are).
#[inline(always)]
unsafe fn contractions<const CAMEL: bool>(p: *const u8, qs: V, x: [u64; 8], st: &mut [u64; 8]) -> usize {
    let qw = words(qs);
    let mut lanes = _mm512_test_epi64_mask(qs, qs) as u32;
    let mut last_end = usize::MAX;
    while lanes != 0 {
        let wi = lanes.trailing_zeros() as usize;
        lanes &= lanes - 1;
        let mut w = *qw.get_unchecked(wi & 7);
        while w != 0 {
            let i = 64 * wi + w.trailing_zeros() as usize;
            w &= w - 1;
            if i >= 510 {
                return i;
            }
            // a quote right after a suffix does not begin another one
            if CAMEL && i == last_end {
                continue;
            }
            let len = contraction(p.add(i));
            if len == 0 {
                continue;
            }
            let e = i + len;
            if CAMEL {
                for j in i..e {
                    *st.get_unchecked_mut(j / 64) &= !(1u64 << (j % 64));
                }
                last_end = e;
            }
            if e < 512 {
                *st.get_unchecked_mut(e / 64) |= 1u64 << (e % 64);
                // the letters of the suffix say nothing about the case of
                // a chunk that begins with a caseless letter
                if CAMEL && x[e / 64] >> (e % 64) & 1 == 1 {
                    return e + 1;
                }
            }
        }
    }
    512
}

/// Starts below the returned cut are exact although what follows the window
/// (or the first unresolved byte, at `cut`) is unknown.
#[cold]
#[inline(never)]
unsafe fn exact_below(p: *const u8, mut cut: usize, q_open: usize) -> usize {
    let is_ws = |i: usize| matches!(*p.add(i), b' ' | 9..=13);
    let lim = cut;
    while cut > 0 && is_ws(cut - 1) {
        cut -= 1;
    }
    // a quote whose suffix may continue past the known bytes: whether it
    // starts a chunk is open
    for i in lim.saturating_sub(2)..lim.min(511) {
        if *p.add(i) == b'\'' {
            cut = cut.min(i);
        }
    }
    cut.min(q_open)
}

/// Append the positions of the set bits of `w` (+ `base`) to `op[k..]`; writes
/// up to 64 entries.
#[inline(always)]
unsafe fn extract(w: u64, base: usize, op: *mut u32, k: usize) -> usize {
    let comp = _mm512_maskz_compress_epi8(w, lda(RAMP.0.as_ptr()));
    let cnt = w.count_ones() as usize;
    let vb = _mm512_set1_epi32(base as i32);
    let d = op.add(k);
    _mm512_storeu_si512(d as *mut _, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(comp)), vb));
    _mm512_storeu_si512(d.add(16) as *mut _, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(comp)), vb));
    if cnt > 32 {
        _mm512_storeu_si512(d.add(32) as *mut _, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(comp)), vb));
        _mm512_storeu_si512(d.add(48) as *mut _, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(comp)), vb));
    }
    k + cnt
}

const AHEAD: usize = 2048;

/// What `fill_windows` needs beyond the text.
#[derive(Default)]
pub struct Cx<'a> {
    /// Cut chunks between 3-byte characters that no merge can join.
    pub cuts: Option<&'a PairCuts>,
    /// Windows with kana or ideographs seen without a cut table.
    pub cjk: u32,
    /// Validate the text as UTF-8; `bad` is set if it is not.
    pub check: bool,
    pub bad: bool,
    /// the last window had non-ASCII bytes
    na: bool,
}

impl<'a> Cx<'a> {
    pub fn new(cuts: Option<&'a PairCuts>, check: bool) -> Self {
        Cx { cuts, check, ..Default::default() }
    }
}

/// Is there a window scanner for this grammar?
pub fn covers(kind: Pretok) -> bool {
    matches!(
        kind,
        Pretok::CamelCase { contractions: true, max_digits: 3 } | Pretok::Generic { max_digits: 3 | 1, marks: false, no_nl: false }
    )
}

/// Shortest text worth a window of its own.
pub const TAIL_MIN: usize = 64;

/// One round of [`fill_windows`], or [`fill_tail`] near the end of the text,
/// for a grammar that is [`covers`]ed.
#[inline]
pub unsafe fn fill(kind: Pretok, b: &[u8], pos: usize, stop: usize, op: *mut u32, k: usize, limit: usize, cx: &mut Cx) -> (usize, usize, bool) {
    macro_rules! go { ($c:literal, $k:literal) => {
        if pos + 514 <= stop { fill_windows::<$c, $k>(b, pos, stop, op, k, limit, cx) } else { fill_tail::<$c, $k>(b, pos, stop, op, k, cx) }
    }; }
    match kind {
        Pretok::CamelCase { .. } => go!(true, 3),
        Pretok::Generic { max_digits: 3, .. } => go!(false, 3),
        _ => go!(false, 1),
    }
}

/// Cut points among the characters of the window at `p`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn pair_cuts(p: *const u8, t: &PairCuts, cu: &mut [u64; 8]) {
    // the 3-byte characters in order, as 16-bit numbers; `code[0]` is unused
    let mut code = std::mem::MaybeUninit::<[u16; 1 + 176 + 48]>::uninit();
    let cp = code.as_mut_ptr() as *mut u16;
    let mut lead = [0u64; 8];
    let mut n = 0usize;
    let (hi4, hi2) = (_mm512_set1_epi8(0xF0u8 as i8), _mm512_set1_epi8(0xC0u8 as i8));
    for j in 0..8 {
        let q = p.add(64 * j);
        let x = _mm512_loadu_si512(q as *const _);
        let a = _mm512_loadu_si512(q.add(1) as *const _);
        let b = _mm512_loadu_si512(q.add(2) as *const _);
        let m = _mm512_cmpeq_epi8_mask(_mm512_and_si512(x, hi4), _mm512_set1_epi8(0xE0u8 as i8));
        let hi = tl!((A & B) | (C & !B), _mm512_slli_epi16::<4>(x), hi4, _mm512_srli_epi16::<2>(a));
        let lo = tl!((A & B) | (C & !B), _mm512_slli_epi16::<6>(a), hi2, b);
        let hi = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(_mm512_maskz_compress_epi8(m, hi)));
        let lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(_mm512_maskz_compress_epi8(m, lo)));
        _mm512_storeu_si512(cp.add(1 + n) as *mut _, _mm512_or_si512(_mm512_slli_epi16::<8>(hi), lo));
        lead[j] = m;
        n += m.count_ones() as usize;
    }
    // bit i: characters i - 1 and i can be cut apart
    let mut bits = [0u64; 5];
    let one = _mm512_set1_epi32(1);
    let has = |t: &[u32; 32], i: V| {
        let w = _mm512_permutex2var_epi32(_mm512_load_si512(t.as_ptr() as *const _), _mm512_srli_epi32::<5>(i), _mm512_load_si512(t.as_ptr().add(16) as *const _));
        _mm512_rorv_epi32(w, i)
    };
    let sh = |n: u32| _mm_cvtsi32_si128(n as i32);
    let (s0, s1, s2) = (sh(t.shift), sh(t.shift - 5), sh(t.shift - 10));
    for k in 0..n.div_ceil(16) {
        let q = cp.add(1 + 16 * k);
        let y = _mm512_cvtepu16_epi32(_mm256_loadu_si256(q as *const _));
        let x = _mm512_cvtepu16_epi32(_mm256_loadu_si256(q.sub(1) as *const _));
        let key = _mm512_or_si512(_mm512_slli_epi32::<16>(y), x);
        let h = _mm512_mullo_epi32(_mm512_xor_si512(key, _mm512_srli_epi32::<15>(key)), _mm512_set1_epi32(PairCuts::MUL as i32));
        let w = _mm512_i32gather_epi32::<4>(_mm512_srl_epi32(h, s0), t.bloom.as_ptr() as *const _);
        // joined: both bits are set, or parts of the characters may join
        let j = _mm512_and_si512(_mm512_rorv_epi32(w, _mm512_srl_epi32(h, s1)), _mm512_rorv_epi32(w, _mm512_srl_epi32(h, s2)));
        let cell = tl!((A & B) | (C & !B), _mm512_srli_epi32::<6>(y), _mm512_set1_epi32(0x3C0), x);
        let mut j = _mm512_or_si512(j, has(&t.odd, _mm512_and_si512(cell, _mm512_set1_epi32(1023))));
        if t.keep {
            let low = _mm512_set1_epi32(1023);
            j = tl!(A | B | C, j, has(&t.keep_after, _mm512_and_si512(x, low)), has(&t.keep_before, _mm512_and_si512(y, low)));
        }
        bits[k / 4] |= (_mm512_testn_epi32_mask(j, one) as u64) << (16 * (k % 4));
    }
    // back to text positions; only characters that touch
    let (mut at, mut before) = (0usize, 0u64);
    for j in 0..8 {
        let m = lead[j];
        let w = bits[at / 64] >> (at % 64) | bits[at / 64 + 1] << 1 << (63 - at % 64);
        cu[j] = _pdep_u64(w, m) & (m << 3 | before >> 61);
        before = m;
        at += m.count_ones() as usize;
    }
}

/// The last start in the window at `p` that can be trusted, given the first
/// unresolved byte and the first open quote (0: none).
#[inline(never)]
unsafe fn last_start(p: *const u8, st: &[u64; 8], cut: usize, q_open: usize) -> usize {
    let cut = exact_below(p, cut, q_open);
    for i in (0..cut.div_ceil(64)).rev() {
        let w = if cut < 64 * i + 64 { st[i] & ((1 << (cut & 63)) - 1) } else { st[i] };
        if w != 0 {
            return 64 * i + 63 - w.leading_zeros() as usize;
        }
    }
    0
}

/// Append the ends given by the starts `st` and cut points `cu` below the
/// chunk start `e`, and `e` itself.
#[inline(always)]
unsafe fn put_ends(mut st: [u64; 8], cu: &mut [u64; 8], cuts: bool, e: usize, pos: usize, op: *mut u32, mut k: usize) -> usize {
    if cuts {
        for i in 0..8 {
            st[i] |= std::mem::take(&mut cu[i]);
        }
    }
    let last = (e / 64) & 7;
    st[last] = _bzhi_u64(st[last], (e % 64) as u32) | 1u64 << (e % 64);
    for i in 0..=last {
        k = extract(st[i], pos + 64 * i, op, k);
    }
    k
}

/// Windows from `pos` while they fit below `stop`; appends chunk ends (and
/// cut points, see [`Cx::cuts`]) to `op[k..]` until `k >= limit`. Returns (k,
/// pos, stuck): `stuck` when the window at `pos` gives no trusted start (the
/// block scanner takes over). `pos` always is a chunk start. Needs `pos + 514
/// <= stop`; `op` has room for `limit + 576` entries.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
pub unsafe fn fill_windows<const CAMEL: bool, const K: u32>(b: &[u8], mut pos: usize, stop: usize, op: *mut u32, mut k: usize, limit: usize, cx: &mut Cx) -> (usize, usize, bool) {
    let mut cu = [0u64; 8];
    while pos + 514 <= stop && k < limit {
        let p = b.as_ptr().add(pos);
        // the text of a later batch: between batches the hardware prefetcher
        // falls behind the 512-byte steps
        for j in 0..8 {
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD + 64 * j) as *const i8);
        }
        let (mut st, cut, q_open, x) = window::<CAMEL, K>(p, cx, &mut cu);
        st[0] &= !1;
        // mostly there is a certain boundary near the end, known without
        // waiting for the rules
        let e = if x != 0 && x < cut.min(q_open) { x } else { last_start(p, &st, cut, q_open) };
        if e == 0 {
            return (k, pos, true);
        }
        if cx.check && cx.na {
            check_utf8(b, pos, pos + e, cx);
        }
        k = put_ends(st, &mut cu, cx.cuts.is_some(), e, pos, op, k);
        pos += e;
    }
    (k, pos, false)
}

/// [`fill_windows`] for the last `stop - pos < 514` bytes: one window over a
/// copy of them. `stop` is the end of the text or a chunk start.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,gfni,bmi1,bmi2,lzcnt,popcnt")]
pub unsafe fn fill_tail<const CAMEL: bool, const K: u32>(b: &[u8], pos: usize, stop: usize, op: *mut u32, k: usize, cx: &mut Cx) -> (usize, usize, bool) {
    let left = stop - pos;
    let have = (b.len() - pos).min(514);
    // A run of blanks to the end of the text is one chunk, like one that goes
    // on beyond the window, so blanks can stand for the end.
    let mut t = A64([b' '; 576]);
    std::ptr::copy_nonoverlapping(b.as_ptr().add(pos), t.0.as_mut_ptr(), have);
    let p = t.0.as_ptr();
    let mut cu = [0u64; 8];
    cx.na = false;
    let (mut st, cut, q_open, x) = window::<CAMEL, K>(p, cx, &mut cu);
    st[0] &= !1;
    let known = cut.min(q_open);
    let e = if pos + have == b.len() && left < 510 && known >= left {
        left
    } else if x != 0 && x < known {
        x.min(left)
    } else {
        last_start(p, &st, cut, q_open).min(left)
    };
    if e == 0 {
        return (k, pos, true);
    }
    if cx.check && cx.na {
        check_utf8(b, pos, pos + e, cx);
    }
    (put_ends(st, &mut cu, cx.cuts.is_some(), e, pos, op, k), pos + e, false)
}

/// `b[lo..hi]` starts and ends between characters if `b` is valid.
#[inline(never)]
fn check_utf8(b: &[u8], lo: usize, hi: usize, cx: &mut Cx) {
    cx.na = false;
    cx.bad |= simdutf8::basic::from_utf8(&b[lo..hi]).is_err();
}

pub fn supported() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512dq") && is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("avx512vbmi2")
        && is_x86_feature_detected!("gfni") && is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt") && is_x86_feature_detected!("popcnt")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pretok::next_chunk_end;

    fn kinds() -> [(Pretok, bool, u32); 3] {
        [
            (Pretok::CamelCase { contractions: true, max_digits: 3 }, true, 3),
            (Pretok::Generic { max_digits: 3, marks: false, no_nl: false }, false, 3),
            (Pretok::Generic { max_digits: 1, marks: false, no_nl: false }, false, 1),
        ]
    }
    unsafe fn run(camel: bool, kd: u32, b: &[u8], pos: usize, stop: usize, op: *mut u32, k: usize, limit: usize) -> (usize, usize, bool) {
        let mut cx = Cx::default();
        match (camel, kd) {
            (true, _) => fill_windows::<true, 3>(b, pos, stop, op, k, limit, &mut cx),
            (false, 3) => fill_windows::<false, 3>(b, pos, stop, op, k, limit, &mut cx),
            _ => fill_windows::<false, 1>(b, pos, stop, op, k, limit, &mut cx),
        }
    }
    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// Every end the windows give must equal the serial scan's.
    fn check(t: &[u8]) -> usize {
        let mut covered = 0;
        for (kind, camel, kd) in kinds() {
            let mut out = vec![0u32; t.len() + 1024];
            let mut pos = 0;
            while pos < t.len() {
                let (k, npos, _) = unsafe { run(camel, kd, t, pos, t.len(), out.as_mut_ptr(), 0, usize::MAX) };
                let mut a = pos;
                for &e in &out[..k] {
                    let want = next_chunk_end(kind, t, a);
                    if want != e as usize {
                        let lo = a.saturating_sub(40);
                        let hi = (want.max(e as usize) + 20).min(t.len());
                        panic!("{kind:?}: chunk at {a} (window {pos}, offset {}): got end {e}, want {want}: {:?}", a - pos, String::from_utf8_lossy(&t[lo..hi]));
                    }
                    a = e as usize;
                }
                assert_eq!(a, npos);
                covered += npos - pos;
                pos = npos;
                // step over whatever the windows leave to the block scanner
                for _ in 0..3 { if pos < t.len() { pos = next_chunk_end(kind, t, pos); } }
            }
        }
        covered
    }

    const POOL: &[&str] = &[
        " the", " quick", " Brown", " fox", "jumps", " over", ",", ".", "!", "?", " (", ")", "\"", " \"", "'s", "'t", "'re", "'LL", "'lL",
        "'d", "'m", " '", "''", "'x", "don", "it", " 1", "2", " 2024", "123456", "7", "1234567890123456789", "\n", "\n\n", " \n", "\t", "  ", "   ",
        "\r\n", "#", "//", "/", ";\n//", ".\n/\n/", "->", "==", " = ", "x_y", "(a)", "[0]", "{", "}", ";", ":", "--", "...", "a", "B", "Z", "'", " .",
        "\x0b", "\x0c", "HTTPServer", "camelCase", "getX", "ABc", "é", "É", "\u{a0}", "½", "’", " “", "”", "—", " –", "…", "×", "÷", "café", "Ö", "\u{2028}",
        "\u{202f}", "\u{200b}", "’s", "‘", "漢", "Привет", "МИР", "миР", "Ёлка", "іЇ", "ѣ", "«", "»", " «", "№", "تح", "ِ", "ّ", "العربية", " كتاب", "،", "؟", "٣", "۴", "پ",
        "ـ", "中文", "中文API", "x中Y", "X中y", "，", "。", "「", "」", "、", "的", "ひら", "カタカナ", "ー", "・", "々", "〇", "　", "１２", "Ａｂ", "（", "）", "：", "！", "䷀", "鿿", "한국어", "뷁",
        "Łódź", "ő", "ŉ", "ΑΒγ", "ς", "שלום", "ְ", "हिन्दी", "€", "™", "→", "ǅ", "aǅ", "ª", "²", "µ", "·", "\u{ad}", "\u{600}", "\u{61c}", "ʰ", "ﬁ", "､", "ｱ", " мир", "😀", "ſ", "'ſ", "\u{301}", "ß", "ÿ", "\n  \n", "\n    ", "\n \n \n", "     ", ")\n", ")\n\n  x", "ñ", " à",
    ];

    #[test]
    fn wide_equals_serial() {
        if !supported() { return; }
        let iters: usize = std::env::var("BLOCKSCAN_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
        let mut s = 7u64;
        let (mut cov, mut tot) = (0usize, 0usize);
        for it in 0..iters {
            let n = 600 + (lcg(&mut s) % 1200) as usize;
            // rare: share of non-ASCII and odd pieces varies by text
            let na = [1000u64, 200, 40, 8, 2, 1][it % 6];
            let sub = 1 + (lcg(&mut s) as usize) % POOL.len();
            let off = (lcg(&mut s) as usize) % POOL.len();
            let mut t = String::new();
            while t.len() < n {
                let w = POOL[(off + (lcg(&mut s) as usize) % sub) % POOL.len()];
                if w.is_ascii() || lcg(&mut s) % na == 0 { t.push_str(w); } else { t.push(' '); }
            }
            cov += check(t.as_bytes());
            tot += 3 * t.len();
        }
        // raw byte soup over the interesting characters
        const C: &[u8] = b"/ /\n\r''sStTlLeErRvVdDmMaAxX19 \t.,;\x0b\x0c";
        for _ in 0..iters {
            let n = 520 + (lcg(&mut s) % 700) as usize;
            let t: Vec<u8> = (0..n).map(|_| C[(lcg(&mut s) as usize) % C.len()]).collect();
            cov += check(&t);
            tot += 3 * t.len();
        }
        eprintln!("windows covered {:.1}% of {tot} bytes", 100.0 * cov as f64 / tot as f64);
    }

    /// Texts of every length up to a few windows, whole and as a part of a
    /// longer text; valid and broken UTF-8.
    #[test]
    fn wide_tails() {
        if !supported() { return; }
        let mut s = 3u64;
        for it in 0..3000usize {
            let n = 1 + it % 700;
            let sub = 1 + (lcg(&mut s) as usize) % POOL.len();
            let off = (lcg(&mut s) as usize) % POOL.len();
            let mut t = String::new();
            while t.len() < n + 100 {
                let w = POOL[(off + (lcg(&mut s) as usize) % sub) % POOL.len()];
                if w.is_ascii() || it % 3 != 0 { t.push_str(w); }
                else { t.push('a'); }
            }
            let mut n = n;
            while !t.is_char_boundary(n) { n += 1; }
            for (kind, ..) in kinds() {
                // the end of the text, then a chunk start inside it
                for whole in [false, true] {
                    let b = if whole { t.as_bytes() } else { &t.as_bytes()[..n] };
                    let mut stop = 0;
                    while stop < n { stop = next_chunk_end(kind, b, stop); }
                    let mut out = vec![0u32; b.len() + 1200];
                    let (mut pos, mut a, mut turns) = (0, 0, 0);
                    let mut cx = Cx::new(None, true);
                    while pos < stop {
                        turns += 1;
                        assert!(turns < 2000);
                        let (k, np, stuck) = unsafe { fill(kind, b, pos, stop, out.as_mut_ptr(), 0, usize::MAX, &mut cx) };
                        for &e in &out[..k] {
                            let want = next_chunk_end(kind, b, a);
                            assert_eq!(e as usize, want, "{kind:?} n {n} stop {stop} of {} at {a}: {:?}", b.len(), String::from_utf8_lossy(&b[a.saturating_sub(30)..(want + 30).min(b.len())]));
                            a = want;
                        }
                        assert_eq!(a, np);
                        pos = np;
                        if stuck { pos = next_chunk_end(kind, b, pos); a = pos; }
                    }
                    assert_eq!(pos, stop);
                    assert!(!cx.bad);
                }
            }
            // one broken byte: found, or in a part that no window took
            if n > 1 {
                let mut b = t.as_bytes()[..n].to_vec();
                let i = lcg(&mut s) as usize % n;
                b[i] = [0x80, 0xFF, 0xC3, 0xE2, 0x41][it % 5];
                let bad = std::str::from_utf8(&b).is_err();
                let kind = kinds()[it % 3].0;
                let mut out = vec![0u32; b.len() + 1200];
                let mut cx = Cx::new(None, true);
                let (mut pos, mut rest_bad) = (0, false);
                while pos < b.len() {
                    let (_, np, stuck) = unsafe { fill(kind, &b, pos, b.len(), out.as_mut_ptr(), 0, usize::MAX, &mut cx) };
                    assert!(np > pos || stuck);
                    pos = np;
                    if stuck { rest_bad = std::str::from_utf8(&b[pos..]).is_err(); break; }
                }
                assert_eq!(bad, cx.bad || rest_bad);
            }
        }
    }

    /// The cut points of the windows are those of the scalar test, and
    /// every chunk boundary is still there.
    #[test]
    fn wide_cuts() {
        if !supported() { return; }
        const C: &[&str] = &["中", "文", "的", "是", "我", "，", "。", "ア", "の", "a", "É", " ", "’", "\u{3000}", "😀", "한", "ệ", "!"];
        let mut s = 5u64;
        // random merges over these characters and parts of them
        let mut arena: Vec<u8> = vec![];
        let mut span = vec![];
        for _ in 0..200 {
            let mut t: Vec<u8> = (0..1 + lcg(&mut s) % 2).flat_map(|_| C[lcg(&mut s) as usize % C.len()].bytes()).collect();
            if lcg(&mut s) % 8 == 0 { t.truncate(t.len() - 1); }
            if lcg(&mut s) % 8 == 0 { t.remove(0); }
            span.push((arena.len() as u32, t.len() as u32));
            arena.extend(t);
        }
        for round in 0..200 {
            let pairs: Vec<_> = (0..1 + round / 4).map(|i| (lcg(&mut s) as u32 % 200, lcg(&mut s) as u32 % 200, i as u32)).collect();
            let own: Vec<u32> = (0..round % 3).map(|_| lcg(&mut s) as u32 % 200).collect();
            let pc = PairCuts::build(&pairs, &span, &arena, own.into_iter());
            let t: String = (0..1500).map(|_| C[lcg(&mut s) as usize % C.len()]).collect();
            let b = t.as_bytes();
            for (kind, camel, _) in kinds() {
                let mut pos = 0;
                let mut out = vec![0u32; b.len() + 1024];
                while pos + 514 <= b.len() {
                    let mut cx = Cx::new(Some(&pc), false);
                    let (k, np, _) = unsafe { if camel { fill_windows::<true, 3>(b, pos, b.len(), out.as_mut_ptr(), 0, 1, &mut cx) } else { fill_windows::<false, 3>(b, pos, b.len(), out.as_mut_ptr(), 0, 1, &mut cx) } };
                    let mut got = out[..k].iter().map(|&e| e as usize);
                    let mut a = pos;
                    let ideo = b[pos..pos + 512].iter().any(|&c| (0xE3..=0xE9).contains(&c));
                    while a < np {
                        let e = next_chunk_end(kind, b, a);
                        for p in a + 3..e {
                            if ideo && p + 3 <= b.len() && b[p] & 0xF0 == 0xE0 && b[p - 3] & 0xF0 == 0xE0 && pc.is_cut(&b[p - 3..p + 3]) {
                                assert_eq!(got.next(), Some(p), "cut in {a}..{e}");
                            }
                        }
                        assert_eq!(got.next(), Some(e));
                        a = e;
                    }
                    assert_eq!(a, np);
                    pos = next_chunk_end(kind, b, np);
                }
            }
        }
    }

    /// Real scripts without spaces, long runs and random cuts of them; and
    /// the claim behind `G_IDEO`.
    #[test]
    fn wide_scripts() {
        for cp in (0x4000..0xA000).chain(0xB000..0xD000) {
            let c = crate::unicode::classify_fine(cp);
            assert!(c == b'L' || (0x4DC0..0x4E00).contains(&cp) || cp >= 0x9FC0 && cp < 0xA000, "{cp:x}");
        }
        if !supported() { return; }
        const T: &[&str] = &["中文API，使用API接口AB's中Bc ABجد جABد جAB，نB, ", "Съешь же ещё этих мягких французских булок, да выпей чаю. «ВДНХ» — 1939 г.; ", "نص حكيم له سر قاطع وذو شأن عظيم مكتوب على ثوب أخضر، ومغلف بجلد أزرق؟ ", "مَرْحَبًا بِكُمْ (2024) ", "天地玄黄，宇宙洪荒。日月盈昃，辰宿列张。API接口v2：「测试」", "いろはにほへと ちりぬるを、カタカナー・ＡＢＣ１２３。", "Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich – „ja“. "];
        let mut s = 11u64;
        for it in 0..300usize {
            let mut t = String::new();
            while t.len() < 3000 {
                let w: Vec<char> = T[if it % 3 == 0 { it % T.len() } else { lcg(&mut s) as usize % T.len() }].chars().collect();
                let a = lcg(&mut s) as usize % w.len();
                let n = 1 + lcg(&mut s) as usize % (w.len() - a).max(1);
                t.extend(&w[a..(a + n).min(w.len())]);
            }
            check(t.as_bytes());
        }
    }
}
