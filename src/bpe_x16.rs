//! Many words at a time through the merge loop (AVX-512).
//!
//! A word is a lane, and token `i` of sixteen words is one register. Every
//! step merges the lowest-ranked pair of each word. The pair lookups of all
//! groups of sixteen go to common lists and are answered together, so the
//! cache misses of up to 64 unrelated words overlap and no branch depends on
//! a single word. The order of merges in a word is that of the scalar loop:
//! lowest rank first, leftmost among equals.

use super::*;
use std::arch::x86_64::*;

pub(crate) const LANES: usize = 16;
/// longest word, in bytes
pub(crate) const MAX_LEN: usize = 31;
const ROWS: usize = MAX_LEN + 3;

/// byte -> token id / merge bits, laid out for `vpermi2b`
#[repr(C, align(64))]
pub(crate) struct ByteTables {
    id: [u8; 256],
    lr: [u8; 256],
}

/// bits of a token's position in a `Grid::key`
const POS_BITS: u32 = 5;

/// groups of sixteen words
pub(crate) const GROUPS: usize = 4;
/// most pairs the first pass can ask for, plus a register
const ASK: usize = MAX_LEN * LANES * GROUPS + LANES;

#[repr(C, align(64))]
pub(crate) struct Grid {
    /// `tok[g][i][w]`: token `i` of word `w` of group `g`, merge bits on top
    pub(crate) tok: [[[u32; LANES]; ROWS]; GROUPS],
    /// `key[g][i][w]`: rank of tokens `i`, `i + 1`, times 32, plus `i`
    key: [[[u32; LANES]; ROWS]; GROUPS],
    /// tokens per word
    pub(crate) len: [[u32; LANES]; GROUPS],
    best: [[u32; LANES]; GROUPS],
    pos: [[u32; LANES]; GROUPS],
    new: [[u32; LANES]; GROUPS],
    /// pairs of small tokens (index into `dense`) and their ranks
    near: [u32; ASK],
    near_rank: [u32; ASK],
    /// all other pairs and their ranks
    far_a: [u32; ASK],
    far_b: [u32; ASK],
    far_rank: [u32; ASK],
    /// far pairs that pass the Bloom filter
    hit_key: [u64; ASK],
    hit_at: [u64; ASK],
    hit_ix: [u64; ASK],
    /// first pass, by byte position: the two halves of the `byte_pair`
    /// entries, and the token that starts there
    lo: [[u32; LANES]; ROWS],
    up: [[u32; LANES]; ROWS],
    made: [[u32; LANES]; ROWS],
    eq: [[u16; MAX_LEN + 1]; GROUPS],
    el: [[u16; MAX_LEN + 1]; GROUPS],
}

impl Grid {
    #[cfg(test)]
    pub(crate) fn new() -> Box<Self> {
        // SAFETY: plain integers
        unsafe { Box::new(std::mem::zeroed()) }
    }

    /// Tokens of word `w` (over all groups); returns their number.
    #[inline(always)]
    pub(crate) fn take(&self, w: usize, out: &mut [u32; 32]) -> u32 {
        let (g, w) = (w / LANES, w % LANES);
        let n = self.len[g][w];
        let t = &self.tok[g];
        // most words end as 2 or 3 tokens
        for i in 0..4 {
            out[i] = t[i][w] & ID;
        }
        for i in 4..n as usize {
            out[i] = t[i][w] & ID;
        }
        n
    }
}

/// Words to merge: up to 31 bytes each (whatever follows them in `text` is
/// ignored), and their lengths.
#[repr(C, align(64))]
pub(crate) struct Words {
    /// bytes 0..16 and 16..32
    pub(crate) text: [[[u64; 2]; LANES * GROUPS]; 2],
    pub(crate) len: [u8; LANES * GROUPS],
}

/// Where the answers for sixteen pairs are in the lists: which words asked,
/// and the place of the first.
#[derive(Clone, Copy, Default)]
struct Asked {
    near: (u16, u16),
    far: (u16, u16),
}

/// Lengths of the two lists.
#[derive(Default)]
struct Lists {
    near: usize,
    far: usize,
}

pub(crate) const ID: u32 = (1 << 30) - 1;
/// a token of two bytes, during the first pass
const MADE: u32 = 1 << 29;

const fn ix(first: usize) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut p = 0;
    while p < 8 {
        let mut w = 0;
        while w < 8 {
            t[p * 8 + w] = ((w / 4) * 64 + (w % 4) * 16 + first + p) as u8;
            w += 1;
        }
        p += 1;
    }
    t
}
#[repr(C, align(64))]
struct A64<T>(T);
static IX: A64<[[u8; 64]; 2]> = A64([ix(0), ix(8)]);
static POS: A64<[u8; 64]> = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (i / 16) as u8;
        i += 1;
    }
    A64(t)
};

impl MergeMap {
    /// Tables for [`Self::merge_x16`]; `None` if this vocabulary or CPU
    /// cannot use it.
    pub(crate) fn x16_tables(&self, singleton: &[u32; 256]) -> Option<Box<ByteTables>> {
        let ok = !self.use_dense_remap
            && !self.byte_pair.is_empty()
            && !self.buckets.is_empty()
            && self.can_lr.len() % 4 == 0
            && singleton.iter().all(|&t| t < 256)
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("bmi2");
        if !ok {
            return None;
        }
        let mut t = Box::new(ByteTables { id: [0; 256], lr: [0; 256] });
        for b in 0..256 {
            t.id[b] = singleton[b] as u8;
            t.lr[b] = self.byte_lr[b];
        }
        Some(t)
    }

    /// First tokens of sixteen words; asks for the pairs that are not two
    /// single bytes. Returns the most tokens of a word.
    ///
    /// A pair of bytes whose rank is below every rank at which one of the two
    /// could merge outward (the shields of `byte_pair`) is merged right away.
    /// Never two that overlap: each would have to come before the other.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn start_x16(&self, bt: &ByteTables, w: &Words, g: &mut Grid, gi: usize, asked: &mut [Asked; MAX_LEN + 1], li: &mut Lists) -> usize {
        let zero = _mm512_setzero_si512();
        let none = _mm512_set1_epi32(-1);
        let one = _mm512_set1_epi32(1);
        let low = _mm512_set1_epi32(0xFFFF);
        let top = _mm512_set1_epi32(3 << 30);
        let over = _mm512_set1_epi32(DENSE_OVERFLOW as i32);
        let made = _mm512_set1_epi32(MADE as i32);
        let g: *mut Grid = g;
        let tok = std::ptr::addr_of_mut!((*g).tok[gi]) as *mut __m512i;
        let key = std::ptr::addr_of_mut!((*g).key[gi]) as *mut __m512i;
        let lo = std::ptr::addr_of_mut!((*g).lo) as *mut __m512i;
        let up = std::ptr::addr_of_mut!((*g).up) as *mut __m512i;
        let by = std::ptr::addr_of_mut!((*g).made) as *mut __m512i;
        // bytes by position: row `p` holds byte `p` of all words
        let mut rows = A64([0u8; 16 * (MAX_LEN + 2)]);
        let mut ids = A64([0u8; 16 * (MAX_LEN + 2)]);
        let lens = _mm_loadu_si128(w.len.as_ptr().add(LANES * gi) as *const _);
        let all_lens = _mm512_broadcast_i32x4(lens);
        let mut len = _mm512_cvtepu8_epi32(lens);
        let hi = _mm512_reduce_max_epu32(len) as usize;
        let t = |tab: &[u8; 256], x: __m512i| {
            let l = |i: usize| _mm512_load_si512(tab.as_ptr().add(64 * i) as *const _);
            _mm512_mask_blend_epi8(_mm512_movepi8_mask(x), _mm512_permutex2var_epi8(l(0), x, l(1)), _mm512_permutex2var_epi8(l(2), x, l(3)))
        };
        let mut valid = [0u16; MAX_LEN + 5];
        let mut posv = _mm512_load_si512(POS.0.as_ptr() as *const _);
        let (i0, i1) = (_mm512_load_si512(IX.0[0].as_ptr() as *const _), _mm512_load_si512(IX.0[1].as_ptr() as *const _));
        let (q0, q1) = (_mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0), _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4));
        for half in 0..if hi > 16 { 2 } else { 1 } {
            let from = w.text[half].as_ptr().add(LANES * gi);
            let load = |i: usize| _mm512_loadu_si512(from.add(4 * i) as *const _);
            let (k0, k1, k2, k3) = (load(0), load(1), load(2), load(3));
            let (a0, b0) = (_mm512_permutex2var_epi8(k0, i0, k1), _mm512_permutex2var_epi8(k0, i1, k1));
            let (a1, b1) = (_mm512_permutex2var_epi8(k2, i0, k3), _mm512_permutex2var_epi8(k2, i1, k3));
            let p = [
                _mm512_permutex2var_epi64(a0, q0, a1),
                _mm512_permutex2var_epi64(a0, q1, a1),
                _mm512_permutex2var_epi64(b0, q0, b1),
                _mm512_permutex2var_epi64(b0, q1, b1),
            ];
            for (j, &p) in p.iter().enumerate() {
                let j = 4 * half + j;
                let v = _mm512_cmplt_epu8_mask(posv, all_lens);
                posv = _mm512_add_epi8(posv, _mm512_set1_epi8(4));
                (valid.as_mut_ptr().add(4 * j) as *mut u64).write_unaligned(v);
                _mm512_store_si512(rows.0.as_mut_ptr().add(64 * j) as *mut _, p);
                _mm512_store_si512(ids.0.as_mut_ptr().add(64 * j) as *mut _, t(&bt.id, p));
            }
        }
        let row = |t: *const u8, i: usize| _mm512_cvtepu8_epi32(_mm_load_si128(t.add(16 * i) as *const _));
        // the two halves of the table entries of bytes `i`, `i + 1`: rank and
        // left shield, right shield and merge bits
        let bp = self.byte_pair.as_ptr();
        let evens = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let odds = _mm512_or_si512(evens, one);
        let mut cur = row(rows.0.as_ptr(), 0);
        for i in 0..hi {
            let next = row(rows.0.as_ptr(), i + 1);
            let at = _mm512_or_si512(_mm512_slli_epi32::<8>(cur), next);
            cur = next;
            let e0 = _mm512_mask_i32gather_epi64::<8>(none, valid[i + 1] as u8, _mm512_castsi512_si256(at), bp as *const _);
            let e1 = _mm512_mask_i32gather_epi64::<8>(none, (valid[i + 1] >> 8) as u8, _mm512_extracti64x4_epi64::<1>(at), bp as *const _);
            _mm512_store_si512(lo.add(i), _mm512_permutex2var_epi32(e0, evens, e1));
            _mm512_store_si512(up.add(i), _mm512_permutex2var_epi32(e0, odds, e1));
        }
        _mm512_store_si512(up.add(hi), none);
        // tokens by the position of their first byte
        let mut left = if self.has_byte_shield { low } else { zero };
        for i in 0..hi {
            let (e, u) = (_mm512_load_si512(lo.add(i)), _mm512_load_si512(up.add(i)));
            let rank = _mm512_and_si512(e, low);
            let m = _mm512_cmplt_epu32_mask(rank, over);
            let m = _mm512_mask_cmplt_epu32_mask(m, rank, left);
            let m = _mm512_mask_cmple_epu32_mask(m, rank, _mm512_and_si512(_mm512_load_si512(up.add(i + 1)), low));
            left = if self.has_byte_shield { _mm512_srli_epi32::<16>(e) } else { zero };
            len = _mm512_mask_sub_epi32(len, m, len, one);
            let byte = _mm512_or_si512(row(ids.0.as_ptr(), i), _mm512_and_si512(_mm512_slli_epi32::<12>(u), top));
            let pair = if self.linear_off != u32::MAX {
                _mm512_or_si512(_mm512_add_epi32(rank, _mm512_set1_epi32(self.linear_off as i32)), _mm512_and_si512(_mm512_slli_epi32::<14>(u), top))
            } else {
                _mm512_mask_i32gather_epi32::<4>(zero, m, rank, self.targets.as_ptr() as *const _)
            };
            _mm512_store_si512(by.add(i), _mm512_maskz_mov_epi32(valid[i], _mm512_mask_or_epi32(byte, m, pair, made)));
        }
        _mm512_store_si512(std::ptr::addr_of_mut!((*g).len[gi]) as *mut _, len);
        let h = _mm512_reduce_max_epu32(len) as usize;
        // close the gaps: token `k` starts at byte `k` to `2k`
        let mut p = zero;
        let (mut prev, mut prev_rank) = (zero, none);
        for k in 0..=h {
            let (mut t, mut r) = (zero, none);
            for i in k..hi.min(2 * k + 1) {
                let m = _mm512_cmpeq_epi32_mask(p, _mm512_set1_epi32(i as i32));
                t = _mm512_mask_mov_epi32(t, m, _mm512_load_si512(by.add(i)));
                r = _mm512_mask_mov_epi32(r, m, _mm512_load_si512(lo.add(i)));
            }
            p = _mm512_add_epi32(p, _mm512_add_epi32(one, _mm512_and_si512(_mm512_srli_epi32::<29>(t), one)));
            _mm512_store_si512(tok.add(k), _mm512_andnot_si512(made, t));
            if k > 0 {
                // the pair of tokens `k - 1`, `k`: known if both are bytes
                let new = _mm512_test_epi32_mask(_mm512_or_si512(prev, t), made);
                let iv = _mm512_set1_epi32(k as i32 - 1);
                let d = _mm512_and_si512(prev_rank, low);
                let ok = _mm512_mask_cmplt_epu32_mask(!new, d, over);
                let mut kv = _mm512_mask_or_epi32(none, ok, _mm512_slli_epi32::<POS_BITS>(d), iv);
                let mut ov = _mm512_mask_cmpeq_epi32_mask(!new, d, over) as u32;
                while ov != 0 {
                    let w = ov.trailing_zeros() as usize;
                    ov &= ov - 1;
                    let r = self.probe_dense_overflow((*g).tok[gi][k - 1][w] & ID, (*g).tok[gi][k][w] & ID);
                    if r != u32::MAX {
                        kv = _mm512_mask_set1_epi32(kv, 1 << w, ((r << POS_BITS) | (k as u32 - 1)) as i32);
                    }
                }
                _mm512_store_si512(key.add(k - 1), kv);
                let can = _mm512_mask_test_epi32_mask(new, _mm512_and_si512(prev, _mm512_srli_epi32::<1>(t)), _mm512_set1_epi32(1 << 30));
                let id = _mm512_set1_epi32((ID & !MADE) as i32);
                asked[k - 1] = Self::ask(g, li, can, _mm512_and_si512(prev, id), _mm512_and_si512(t, id));
            }
            (prev, prev_rank) = (t, r);
        }
        _mm512_store_si512(tok.add(h + 1), zero);
        _mm512_store_si512(key.add(h), none);
        h
    }

    /// Put the pairs `a`, `b` of the words `of` on the lists.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn ask(g: *mut Grid, li: &mut Lists, of: u16, a: __m512i, b: __m512i) -> Asked {
        let near = _mm512_mask_cmplt_epu32_mask(of, _mm512_or_si512(a, b), _mm512_set1_epi32(DENSE_N as i32));
        let far = of & !near;
        let r = Asked { near: (near, li.near as u16), far: (far, li.far as u16) };
        let at = _mm512_or_si512(_mm512_slli_epi32::<DENSE_BITS>(a), b);
        _mm512_storeu_si512((std::ptr::addr_of_mut!((*g).near) as *mut u32).add(li.near) as *mut _, _mm512_maskz_compress_epi32(near, at));
        li.near += near.count_ones() as usize;
        _mm512_storeu_si512((std::ptr::addr_of_mut!((*g).far_a) as *mut u32).add(li.far) as *mut _, _mm512_maskz_compress_epi32(far, a));
        _mm512_storeu_si512((std::ptr::addr_of_mut!((*g).far_b) as *mut u32).add(li.far) as *mut _, _mm512_maskz_compress_epi32(far, b));
        li.far += far.count_ones() as usize;
        r
    }

    /// The answers for one [`Self::ask`], as `rank * 32`; all ones: no merge.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn told(g: &Grid, a: Asked) -> __m512i {
        let v = _mm512_mask_expand_epi32(_mm512_set1_epi32(-1), a.near.0, _mm512_loadu_si512(g.near_rank.as_ptr().add(a.near.1 as usize) as *const _));
        let v = _mm512_mask_expand_epi32(v, a.far.0, _mm512_loadu_si512(g.far_rank.as_ptr().add(a.far.1 as usize) as *const _));
        _mm512_slli_epi32::<POS_BITS>(v)
    }

    /// Ranks of the listed pairs.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn answer(&self, g: &mut Grid, li: &Lists) {
        let none = _mm512_set1_epi32(-1);
        let one = _mm512_set1_epi32(1);
        // pairs of small tokens: the matrix (whatever is behind the end of
        // the list is an old index or 0)
        let mut i = 0;
        while i < li.near {
            let at = _mm512_load_si512(g.near.as_ptr().add(i) as *const _);
            // two entries per 32-bit load, so that the last one stays inside
            let w = _mm512_i32gather_epi32::<4>(_mm512_srli_epi32::<1>(at), self.dense.as_ptr() as *const _);
            let sh = _mm512_slli_epi32::<4>(_mm512_and_si512(at, one));
            let d = _mm512_and_si512(_mm512_srlv_epi32(w, sh), _mm512_set1_epi32(0xFFFF));
            let ok = _mm512_cmplt_epu32_mask(d, _mm512_set1_epi32(DENSE_OVERFLOW as i32));
            _mm512_store_si512(g.near_rank.as_mut_ptr().add(i) as *mut _, _mm512_mask_mov_epi32(none, ok, d));
            let mut ov = _mm512_cmpeq_epi32_mask(d, _mm512_set1_epi32(DENSE_OVERFLOW as i32)) as u32;
            while ov != 0 {
                let j = i + ov.trailing_zeros() as usize;
                ov &= ov - 1;
                g.near_rank[j] = self.probe_dense_overflow(g.near[j] >> DENSE_BITS, g.near[j] & (DENSE_N - 1));
            }
            i += 16;
        }
        // all others: Bloom words, then the buckets of what passes
        let mut nh = 0usize;
        let mut i = 0;
        let mut ixv = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        while i < li.far {
            let a = _mm512_cvtepu32_epi64(_mm256_load_si256(g.far_a.as_ptr().add(i) as *const _));
            let b = _mm512_cvtepu32_epi64(_mm256_load_si256(g.far_b.as_ptr().add(i) as *const _));
            let key = _mm512_or_si512(_mm512_slli_epi64::<43>(a), _mm512_slli_epi64::<PACK_RANK_BITS>(b));
            let h = _mm512_mullo_epi64(_mm512_xor_si512(key, _mm512_srli_epi64::<21>(key)), _mm512_set1_epi64(0x9E37_79B9_7F4A_7C15u64 as i64));
            let hot = _mm512_cmplt_epu64_mask(_mm512_or_si512(a, b), _mm512_set1_epi64(self.hot_t as i64));
            let cold = _mm512_add_epi64(_mm512_srl_epi64(h, _mm_cvtsi32_si128(self.cold_shift as i32)), _mm512_set1_epi64(self.cold_off as i64));
            let at = _mm512_mask_srl_epi64(cold, hot, h, _mm_cvtsi32_si128(self.hot_shift as i32));
            let w = _mm512_i64gather_epi64::<8>(at, self.bloom.as_ptr() as *const _);
            let p = _mm512_ternarylogic_epi64::<0x80>(
                _mm512_rorv_epi64(w, _mm512_srli_epi64::<26>(h)),
                _mm512_rorv_epi64(w, _mm512_srli_epi64::<32>(h)),
                _mm512_rorv_epi64(w, _mm512_srli_epi64::<38>(h)),
            );
            let hit = _mm512_mask_test_epi64_mask(_bzhi_u32(0xFF, (li.far - i).min(8) as u32) as u8, p, _mm512_set1_epi64(1));
            _mm256_store_si256(g.far_rank.as_mut_ptr().add(i) as *mut _, _mm256_set1_epi32(-1));
            _mm512_storeu_si512(g.hit_key.as_mut_ptr().add(nh) as *mut _, _mm512_maskz_compress_epi64(hit, key));
            _mm512_storeu_si512(g.hit_at.as_mut_ptr().add(nh) as *mut _, _mm512_maskz_compress_epi64(hit, at));
            _mm512_storeu_si512(g.hit_ix.as_mut_ptr().add(nh) as *mut _, _mm512_maskz_compress_epi64(hit, ixv));
            nh += hit.count_ones() as usize;
            ixv = _mm512_add_epi64(ixv, _mm512_set1_epi64(8));
            i += 8;
        }
        for i in 0..nh {
            let r = self.probe_bucket_avx512(*g.hit_key.get_unchecked(i), *g.hit_at.get_unchecked(i) as usize);
            *g.far_rank.get_unchecked_mut(*g.hit_ix.get_unchecked(i) as usize) = r;
        }
    }

    /// `rank * 32` and the position; all ones stay all ones.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn with_pos(k: __m512i, i: usize) -> __m512i {
        let m = _mm512_cmplt_epu32_mask(k, _mm512_set1_epi32(-1 << POS_BITS));
        _mm512_mask_or_epi32(_mm512_set1_epi32(-1), m, k, _mm512_set1_epi32(i as i32))
    }

    /// Merge the first `groups * 16` words of `w`. Words of one group should
    /// be of similar length; unused lanes have length 0.
    ///
    /// # Safety
    /// `bt` comes from [`Self::x16_tables`].
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn merge_x16(&self, bt: &ByteTables, w: &Words, groups: usize, g: &mut Grid) {
        let zero = _mm512_setzero_si512();
        let none = _mm512_set1_epi32(-1);
        let one = _mm512_set1_epi32(1);
        let idm = _mm512_set1_epi32(ID as i32);
        let both = _mm512_set1_epi32(1 << 30);
        let linear = self.linear_off != u32::MAX;
        let mut hi = [0usize; GROUPS];
        let mut live = [0u8; GROUPS];
        let mut nl = 0;
        let mut first = [[Asked::default(); MAX_LEN + 1]; GROUPS];
        let mut li = Lists::default();
        for gi in 0..groups.min(GROUPS) {
            hi[gi] = self.start_x16(bt, w, g, gi, &mut first[gi], &mut li);
            live[nl] = gi as u8;
            nl += 1;
        }
        self.answer(g, &li);
        for gi in 0..nl {
            let key = g.key[gi].as_mut_ptr() as *mut __m512i;
            let mut best = none;
            for i in 0..hi[gi] {
                // all ones wherever the other one is known
                let k = _mm512_and_si512(_mm512_load_si512(key.add(i)), Self::with_pos(Self::told(g, first[gi][i]), i));
                _mm512_store_si512(key.add(i), k);
                best = _mm512_min_epu32(best, k);
            }
            _mm512_store_si512(g.best[gi].as_mut_ptr() as *mut _, best);
        }
        let mut asked = [[Asked::default(); 2]; GROUPS];
        loop {
            // the merged tokens
            let mut n = 0;
            for j in 0..nl {
                let gi = live[j] as usize;
                let best = _mm512_load_si512(g.best[gi].as_ptr() as *const _);
                let act = _mm512_cmplt_epu32_mask(best, _mm512_set1_epi32(1 << 30));
                if act == 0 {
                    continue;
                }
                live[n] = gi as u8;
                n += 1;
                let rank = _mm512_srli_epi32::<POS_BITS>(best);
                let new = if linear {
                    // two bits per token: can it merge at all, on which side
                    let t = _mm512_maskz_add_epi32(act, rank, _mm512_set1_epi32(self.linear_off as i32));
                    let w = _mm512_mask_i32gather_epi32::<4>(zero, act, _mm512_srli_epi32::<4>(t), self.can_lr.as_ptr() as *const _);
                    let lr = _mm512_srlv_epi32(w, _mm512_slli_epi32::<1>(_mm512_and_si512(t, _mm512_set1_epi32(15))));
                    _mm512_or_si512(t, _mm512_slli_epi32::<30>(lr))
                } else {
                    _mm512_mask_i32gather_epi32::<4>(zero, act, rank, self.targets.as_ptr() as *const _)
                };
                _mm512_store_si512(g.new[gi].as_mut_ptr() as *mut _, new);
            }
            nl = n;
            if nl == 0 {
                return;
            }
            // close the gap behind each merged token, ask for the new pairs
            let mut li = Lists::default();
            for j in 0..nl {
                let gi = live[j] as usize;
                let h = hi[gi];
                let tok = g.tok[gi].as_mut_ptr() as *mut __m512i;
                let key = g.key[gi].as_mut_ptr() as *mut __m512i;
                let best = _mm512_load_si512(g.best[gi].as_ptr() as *const _);
                let new = _mm512_load_si512(g.new[gi].as_ptr() as *const _);
                let act = _mm512_cmplt_epu32_mask(best, _mm512_set1_epi32(1 << 30));
                let len = _mm512_load_si512(g.len[gi].as_ptr() as *const _);
                let len = _mm512_mask_sub_epi32(len, act, len, one);
                _mm512_store_si512(g.len[gi].as_mut_ptr() as *mut _, len);
                let pos = _mm512_and_si512(best, _mm512_set1_epi32((1 << POS_BITS) - 1));
                _mm512_store_si512(g.pos[gi].as_mut_ptr() as *mut _, pos);
                let left = _mm512_sub_epi32(pos, one);
                let (mut l, mut r) = (zero, zero);
                let mut iv = zero;
                let mut ti = _mm512_load_si512(tok);
                let mut tn = _mm512_load_si512(tok.add(1));
                let mut ki = _mm512_load_si512(key);
                for i in 0..h {
                    let gt = _mm512_mask_cmpgt_epu32_mask(act, iv, pos);
                    let eq = _mm512_mask_cmpeq_epi32_mask(act, iv, pos);
                    let el = _mm512_mask_cmpeq_epi32_mask(act, iv, left);
                    let tnn = _mm512_load_si512(tok.add(i + 2));
                    let kn = _mm512_load_si512(key.add(i + 1));
                    l = _mm512_mask_mov_epi32(l, el, ti);
                    r = _mm512_mask_mov_epi32(r, eq, tnn);
                    _mm512_store_si512(tok.add(i), _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(ti, gt, tn), eq, new));
                    _mm512_store_si512(key.add(i), _mm512_mask_sub_epi32(ki, gt, kn, one));
                    *g.eq[gi].get_unchecked_mut(i) = eq;
                    *g.el[gi].get_unchecked_mut(i) = el;
                    (ti, tn, ki) = (tn, tnn, kn);
                    iv = _mm512_add_epi32(iv, one);
                }
                hi[gi] = h - (_mm512_cmpge_epu32_mask(len, _mm512_set1_epi32(h as i32)) == 0) as usize;
                // a pair can merge only if its left token is some pair's left
                // side and its right token some pair's right side
                let ok = [
                    _mm512_mask_test_epi32_mask(act, _mm512_and_si512(l, _mm512_srli_epi32::<1>(new)), both),
                    _mm512_mask_test_epi32_mask(act, _mm512_and_si512(new, _mm512_srli_epi32::<1>(r)), both),
                ];
                let (l, m, r) = (_mm512_and_si512(l, idm), _mm512_and_si512(new, idm), _mm512_and_si512(r, idm));
                asked[gi] = [Self::ask(g, &mut li, ok[0], l, m), Self::ask(g, &mut li, ok[1], m, r)];
            }
            self.answer(g, &li);
            // hand the answers out
            for j in 0..nl {
                let gi = live[j] as usize;
                let key = g.key[gi].as_mut_ptr() as *mut __m512i;
                let pos = _mm512_load_si512(g.pos[gi].as_ptr() as *const _);
                let kl = _mm512_or_si512(Self::told(g, asked[gi][0]), _mm512_sub_epi32(pos, one));
                let kr = _mm512_or_si512(Self::told(g, asked[gi][1]), pos);
                let mut best = none;
                for i in 0..hi[gi] {
                    let k = _mm512_load_si512(key.add(i));
                    let k = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(k, *g.eq[gi].get_unchecked(i), kr), *g.el[gi].get_unchecked(i), kl);
                    _mm512_store_si512(key.add(i), k);
                    best = _mm512_min_epu32(best, k);
                }
                _mm512_store_si512(g.best[gi].as_mut_ptr() as *mut _, best);
            }
        }
    }
}
