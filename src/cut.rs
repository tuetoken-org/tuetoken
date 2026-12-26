//! Exact BPE cut points inside long runs of 3-byte characters.
//!
//! BPE only ever joins two adjacent symbols `a`, `b` whose pair is in the
//! merge table, and every symbol covers a contiguous run of bytes. So the
//! first merge to span a position `p` of a chunk `T` must join the symbol
//! ending at `p` with the one starting at `p`: some merge pair `(a, b)` with
//! `a == T[i..p]` and `b == T[p..j]`. If no merge pair fits around `p`,
//! nothing ever spans it. The merges on each side then only see their own
//! side, and interleaving the two sides cannot change either one, so
//!
//! ```text
//! merge(T) == merge(T[..p]) ++ merge(T[p..])
//! ```
//!
//! for the plain merge procedure (the whole-chunk vocabulary shortcut of
//! `ignore_merges` models is the caller's business).
//!
//! Long chunks of unsegmented scripts (Chinese, Japanese, Thai) are nearly
//! all distinct, so no cache answers them and each one costs a full merge.
//! Their characters are 3 bytes long, about 70% of the boundaries between
//! them are cut points, and the pieces between cuts (about 4 bytes on
//! average) repeat so often that the chunk caches answer almost all of them.
//!
//! [`Cut3`] only tests positions `p` with a continuation byte before `p` and
//! a 3-byte lead byte (`E0..=EF`) at `p`. A merge pair can only fit around
//! such a `p` if its `a` ends with a continuation byte and its `b` starts
//! with such a lead; each of those pairs adds the key
//! `(a[a.len()-3..], b[..3])` (all of `a` or `b` when shorter). A position is
//! a cut when none of the keys spelled by the bytes around it is in the set.
//! A Bloom filter holds the keys: a false positive only loses a cut, never
//! correctness. `gate` maps the two bytes around `p` to the key shapes that
//! exist for them; between two characters usually only full 3+3-byte keys
//! exist, and that test is one 8-byte load, one multiply and one probe.

use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};

/// Key bytes kept on each side of a position.
const W: usize = 3;
/// Gate bit of the full 3+3-byte key shape.
const G33: u16 = 1 << ((W - 1) * W + (W - 1));
const MASK48: u64 = (1 << 48) - 1;

pub struct Cut3 {
    /// `(byte at p) << 8 | (byte before p)` -> bitmask of key shapes, bit
    /// `(k - 1) * W + (m - 1)` for `k` key bytes left of `p` and `m` right of
    /// it, or `UNTESTED` for byte pairs that are not a continuation byte and a
    /// 3-byte lead. Text of one script touches only a few of its lines.
    gate: Box<[u16]>,
    bloom: Box<[u64]>,
    /// log2 of `bloom.len()`.
    bits: u32,
    /// `ignore_merges` models only: per token, does the token's own merge give
    /// back just itself (0 = not known yet, 1 = yes, 2 = no). There a
    /// single-token piece read from a cache may come from the whole-chunk
    /// shortcut, which a piece must not take unless the two agree.
    self_enc: Option<Box<[AtomicU8]>>,
    /// [`char_index`] of a 3-byte character -> the plain merge of that one
    /// character: token + 1, `CHAR_MULTI` if it merges to several tokens, 0
    /// if not computed yet.
    char_tok: Box<[AtomicU32]>,
}

/// `char_tok` value of a character that merges to more than one token.
pub const CHAR_MULTI: u32 = u32::MAX;

/// Gate value of a position that is never tested (never a cut).
const UNTESTED: u16 = 1 << 15;

/// Index of the 3 bytes in the low bytes of `w` (little-endian) when they are
/// `E0..=EF`, `80..=BF`, `80..=BF` (one 3-byte character, or a malformed one:
/// the index is a bijection on those byte triples).
#[inline(always)]
pub fn char_index(w: u32) -> usize {
    ((w & 0x0F) | (w >> 4 & 0x3F0) | (w >> 6 & 0xFC00)) as usize
}

/// Are the 3 low bytes of `w` (little-endian) a 3-byte lead and two
/// continuation bytes?
#[inline(always)]
pub fn is_char3(w: u32) -> bool {
    w & 0x00C0_C0F0 == 0x0080_80E0
}

/// The key of `k` bytes `l` (left of p) and `m` bytes `r` (right of p), both
/// little-endian in their low bytes. The full 3+3 shape is the plain 6-byte
/// window (top bytes 0, what one 8-byte load at `p - 3` gives after masking);
/// shorter shapes carry a nonzero tag in the top byte.
#[inline(always)]
fn key(l: u64, k: usize, r: u64, m: usize) -> u64 {
    if k == W && m == W {
        l | r << 24
    } else {
        l | r << (8 * k) | ((k * W + m) as u64) << 56
    }
}

/// Bloom word and the two bits of key `k` in a filter of `2^bits` words.
#[inline(always)]
fn word_mask(k: u64, bits: u32) -> (usize, u64) {
    let h = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let w = (h >> (64 - bits)) as usize;
    let b1 = (h >> (64 - bits - 6)) & 63;
    let b2 = (h >> (64 - bits - 12)) & 63;
    (w, 1u64 << b1 | 1u64 << b2)
}

/// Little-endian value of `b[i..i + len]` (len <= 8), reading only those bytes.
#[inline(always)]
fn le(b: &[u8], i: usize, len: usize) -> u64 {
    let mut x = 0u64;
    for (j, &v) in b[i..i + len].iter().enumerate() {
        x |= (v as u64) << (8 * j);
    }
    x
}

impl Cut3 {
    /// Build from the merge pairs `(a, b, _)` (token ids) and each token's
    /// bytes (`span[t] = (offset, len)` into `arena`).
    pub fn build(pairs: &[(u32, u32, u32)], span: &[(u32, u32)], arena: &[u8], ignore_merges: bool) -> Cut3 {
        // Per token, one sequential pass: can it be the `a` (ends with a
        // continuation byte) or the `b` (starts with a 3-byte lead) of a pair
        // around a tested position? Only such pairs (~10%) are looked at.
        let flags: Vec<u8> = span
            .iter()
            .map(|&(o, l)| {
                let (o, l) = (o as usize, l as usize);
                if l == 0 || o + l > arena.len() {
                    return 0;
                }
                // SAFETY: 1 <= l and o + l <= arena.len().
                let (f, z) = unsafe { (*arena.get_unchecked(o), *arena.get_unchecked(o + l - 1)) };
                ((f & 0xF0 == 0xE0) as u8) << 1 | (z & 0xC0 == 0x80) as u8
            })
            .collect();
        let mut gate = vec![UNTESTED; 1 << 16].into_boxed_slice();
        for y in 0xE0..=0xEFusize {
            gate[y << 8 | 0x80..=y << 8 | 0xBF].fill(0);
        }
        let mut keys: Vec<u64> = Vec::new();
        let nt = flags.len();
        for &(a, b, _) in pairs {
            let (a, b) = (a as usize, b as usize);
            if a >= nt || b >= nt {
                continue;
            }
            // SAFETY: both indices < flags.len() == span.len().
            if unsafe { *flags.get_unchecked(a) & *flags.get_unchecked(b) >> 1 } & 1 == 0 {
                continue;
            }
            let ((ao, al), (bo, bl)) = (span[a], span[b]);
            let (ao, al, bo, bl) = (ao as usize, al as usize, bo as usize, bl as usize);
            let (k, m) = (al.min(W), bl.min(W));
            let (l, r) = (le(arena, ao + al - k, k), le(arena, bo, m));
            let (last, first) = (arena[ao + al - 1], arena[bo]);
            gate[(first as usize) << 8 | last as usize] |= 1 << ((k - 1) * W + m - 1);
            keys.push(key(l, k, r, m));
        }
        // About 8 keys per 64-bit word: 2 of 64 bits per key, ~5% false positives.
        let words = (keys.len() / 8).next_power_of_two().max(512);
        let bits = words.trailing_zeros();
        let mut bloom = vec![0u64; words].into_boxed_slice();
        for &k in &keys {
            let (w, mask) = word_mask(k, bits);
            bloom[w] |= mask;
        }
        if std::env::var_os("TUETOKEN_CUT_DEBUG").is_some() {
            let odd = gate.iter().filter(|&&g| g != 0 && g != G33 && g != UNTESTED).count();
            eprintln!(
                "tuetoken: cut filter: {} keys, {} KiB Bloom filter, {} of 1024 gate cells with short key shapes",
                keys.len(),
                words * 8 / 1024,
                odd
            );
        }
        let self_enc = ignore_merges.then(|| (0..span.len()).map(|_| AtomicU8::new(0)).collect());
        let char_tok = (0..1usize << 16).map(|_| AtomicU32::new(0)).collect();
        Cut3 { gate, bloom, bits, self_enc, char_tok }
    }

    #[inline(always)]
    fn has(&self, k: u64) -> bool {
        let (w, mask) = word_mask(k, self.bits);
        // SAFETY: w < 2^bits == bloom.len().
        unsafe { *self.bloom.get_unchecked(w) & mask == mask }
    }

    /// Is `p` an exact cut point of a chunk `buf[lo..hi]` with `lo + 3 <= p`
    /// and `p + 3 <= hi <= buf.len()`? Only positions with a continuation byte
    /// before them and a 3-byte lead at them can be (others answer no).
    #[cfg(test)]
    pub fn is_cut(&self, buf: &[u8], p: usize) -> bool {
        debug_assert!(p >= W && p + W <= buf.len());
        let win = if p + 5 <= buf.len() {
            // SAFETY: p - 3 + 8 <= buf.len().
            u64::from_le(unsafe { (buf.as_ptr().add(p - W) as *const u64).read_unaligned() })
        } else {
            le(buf, p - W, 2 * W)
        };
        self.is_cut_win(buf, p, win)
    }

    /// [`Self::is_cut`] given `win`, the little-endian bytes from `p - 3` (at
    /// least 6 of them).
    #[inline(always)]
    pub fn is_cut_win(&self, buf: &[u8], p: usize, win: u64) -> bool {
        // SAFETY: a u16 index into a 2^16-entry table.
        let g = unsafe { *self.gate.get_unchecked((win >> 16) as u16 as usize) };
        if g == G33 {
            return !self.has(win & MASK48);
        }
        if g == 0 {
            return true;
        }
        if g == UNTESTED {
            return false;
        }
        self.is_cut_general(buf, p, g)
    }

    #[cold]
    #[inline(never)]
    fn is_cut_general(&self, buf: &[u8], p: usize, mut g: u16) -> bool {
        while g != 0 {
            let s = g.trailing_zeros() as usize;
            g &= g - 1;
            let (k, m) = (s / W + 1, s % W + 1);
            if self.has(key(le(buf, p - k, k), k, le(buf, p, m), m)) {
                return false;
            }
        }
        true
    }

    /// The cached plain merge of the 3-byte character with index `i` (see `char_tok`).
    #[inline(always)]
    pub fn char_tok(&self, i: usize) -> u32 {
        // SAFETY: char_index() < 2^16 == char_tok.len().
        unsafe { self.char_tok.get_unchecked(i & 0xFFFF).load(Ordering::Relaxed) }
    }

    #[inline]
    pub fn set_char_tok(&self, i: usize, v: u32) {
        if let Some(c) = self.char_tok.get(i) {
            c.store(v, Ordering::Relaxed);
        }
    }

    /// The self-encoding table (`ignore_merges` models only).
    #[inline(always)]
    pub fn self_enc(&self) -> Option<&[AtomicU8]> {
        self.self_enc.as_deref()
    }
}

/// The same test for text that is scanned 512 bytes at a time (`wide.rs`):
/// only positions between two 3-byte characters, 16 of them per step. A pair
/// of characters `x y` is a cut unless a merge `(a, b)` has `x` at the end of
/// `a` and `y` at the start of `b` (`bloom`), or one of the two is only a part
/// of its character (`odd`).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
pub struct PairCuts {
    /// bit per (low 4 bits of the lead byte of `y`, low 6 bits of the last
    /// byte of `x`)
    pub odd: [u32; 32],
    /// bit per low 10 bits of [`pair_code`]: characters no cut may follow /
    /// may precede, see [`PairCuts::build`]
    pub keep_after: [u32; 32],
    pub keep_before: [u32; 32],
    pub keep: bool,
    /// `32 - log2(bloom.len())`
    pub shift: u32,
    pub bloom: Box<[u32]>,
}

/// The payload bits of a 3-byte character.
#[inline(always)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub fn pair_code(c: &[u8]) -> u32 {
    (c[0] as u32 & 15) << 12 | (c[1] as u32 & 63) << 6 | (c[2] as u32 & 63)
}

#[cfg(target_arch = "x86_64")]
impl PairCuts {
    pub const MUL: u32 = 0x9E37_79B1;

    /// Word and bits of the pair `x y` in `bloom`.
    #[inline(always)]
    fn place(x: u32, y: u32, shift: u32) -> (usize, u32) {
        let k = y << 16 | x;
        let h = (k ^ k >> 15).wrapping_mul(Self::MUL);
        ((h >> shift) as usize, 1 << (h >> (shift - 5) & 31) | 1 << (h >> (shift - 10) & 31))
    }

    /// `own`: tokens that their own bytes do not merge to although they are
    /// taken for a whole chunk (`ignore_merges`). Such a token must not turn
    /// up as a piece, so there is no cut next to one.
    pub fn build(pairs: &[(u32, u32, u32)], span: &[(u32, u32)], arena: &[u8], own: impl Iterator<Item = u32>) -> Box<PairCuts> {
        let bytes = |t: u32| span.get(t as usize).and_then(|&(o, l)| arena.get(o as usize..(o + l) as usize)).unwrap_or(&[]);
        let cont = |b: u8| b & 0xC0 == 0x80;
        let char3 = |c: &[u8]| c[0] & 0xF0 == 0xE0 && cont(c[1]) && cont(c[2]);
        let mut odd = [0u32; 32];
        let mut keys: Vec<(u32, u32)> = Vec::new();
        for &(a, b, _) in pairs {
            let (a, b) = (bytes(a), bytes(b));
            let (Some(&z), Some(&f)) = (a.last(), b.first()) else { continue };
            if !cont(z) || f & 0xF0 != 0xE0 {
                continue;
            }
            let x = &a[a.len().saturating_sub(3)..];
            let whole = x.len() == 3 && char3(x);
            if whole && b.len() >= 3 && char3(b) {
                keys.push((pair_code(x), pair_code(b)));
            } else if whole || (x.len() < 3 && x.iter().all(|&c| cont(c))) {
                let i = (f as usize & 15) << 6 | (z as usize & 63);
                odd[i / 32] |= 1 << (i % 32);
            }
        }
        let bits = (keys.len() / 4).next_power_of_two().clamp(1 << 9, 1 << 15).trailing_zeros();
        let shift = 32 - bits;
        let mut bloom = vec![0u32; 1 << bits].into_boxed_slice();
        for (x, y) in keys {
            let (w, m) = Self::place(x, y, shift);
            bloom[w] |= m;
        }
        let (mut keep_after, mut keep_before) = ([0u32; 32], [0u32; 32]);
        let mut keep = false;
        for t in own {
            let t = bytes(t);
            if t.len() < 3 {
                continue;
            }
            for (c, k) in [(&t[..3], &mut keep_before), (&t[t.len() - 3..], &mut keep_after)] {
                if char3(c) {
                    let i = pair_code(c) as usize & 1023;
                    k[i / 32] |= 1 << (i % 32);
                    keep = true;
                }
            }
        }
        Box::new(PairCuts { odd, keep_after, keep_before, keep, shift, bloom })
    }

    /// Scalar form of the test, for the character pair `c[..6]`.
    #[cfg(test)]
    pub fn is_cut(&self, c: &[u8]) -> bool {
        let (x, y) = (pair_code(&c[..3]), pair_code(&c[3..]));
        let bit = |t: &[u32; 32], i: u32| t[(i & 1023) as usize / 32] >> (i % 32) & 1 == 1;
        let (w, m) = Self::place(x, y, self.shift);
        !(self.bloom[w] & m == m || bit(&self.odd, y >> 12 << 6 | x & 63) || bit(&self.keep_after, x) || bit(&self.keep_before, y))
    }
}

/// Cached answer for token `t` in a self-encoding table, computing it with
/// `merges_to_self` on first use.
#[inline]
pub fn self_encodes(table: &[AtomicU8], t: u32, merges_to_self: impl FnOnce() -> bool) -> bool {
    let Some(c) = table.get(t as usize) else { return false };
    match c.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let ok = merges_to_self();
            c.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
            ok
        }
    }
}
