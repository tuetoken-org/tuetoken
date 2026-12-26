//! SIMD-accelerated UTF-8 transcoding for CPython compact/wide `str` buffers
//! (Latin-1 `u8`, UCS-2 `u16`, and UCS-4 `u32`).
//!
//! Pure-ASCII blocks are narrowed with one vector store. UCS-2 / UCS-4 blocks
//! holding other characters are encoded without a per-character branch:
//! every unit's UTF-8 (1-4 bytes) is computed packed in a 32-bit lane, then
//! the lanes are packed together — with one `VPCOMPRESSB` on AVX-512 VBMI2,
//! or with overlapping 4-byte stores that advance by each unit's length
//! (AVX2, NEON, portable). Latin-1 keeps store-and-skip (non-ASCII is sparse
//! there). Lone UTF-16 surrogates (`0xD800..0xE000`) are rejected
//! with `Err(code_unit_index)` to match CPython `str.encode('utf-8')`.

/// Exact UTF-8 length of `units` (a surrogate counts 3, like the 3 bytes it
/// would take; `units_to_utf8` rejects it). Branch-free, vectorizes.
pub(crate) fn utf8_len<T: Copy + Into<u32>>(units: &[T]) -> usize {
    /// 16-bit sums, which fit a part: vectors hold as many of them as of UCS-2
    /// units.
    #[inline(always)]
    fn count<T: Copy + Into<u32>>(units: &[T]) -> usize {
        let more = |part: &[T]| {
            part.iter().fold(0u16, |n, &u| {
                let c: u32 = u.into();
                n + (c >= 0x80) as u16 + (c >= 0x800) as u16 + (c >= 0x10000) as u16
            }) as usize
        };
        units.len() + units.chunks(1 << 14).map(more).sum::<usize>()
    }
    /// SAFETY: needs AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn count_avx2<T: Copy + Into<u32>>(units: &[T]) -> usize {
        count(units)
    }
    #[cfg(target_arch = "x86_64")]
    if units.len() >= 256 && has_avx2_bmi1() {
        // SAFETY: just checked
        return unsafe { count_avx2(units) };
    }
    count(units)
}

/// Write the UTF-8 of `units` to `dst`; Ok(bytes written) — exactly
/// `utf8_len(units)` — or Err(i) at the first surrogate (which UTF-8 cannot
/// encode, exactly as CPython's `str.encode` refuses). UCS-2 / UCS-4 go
/// through branch-free 16-unit blocks; the rest, a word of ASCII at a time.
/// SAFETY: `dst` must be valid for `utf8_len(units)` writes.
pub(crate) unsafe fn units_to_utf8<T: Copy + Into<u32>>(units: &[T], dst: *mut u8) -> Result<usize, usize> {
    let w = std::mem::size_of::<T>();
    let n = units.len();
    let mut i = 0usize;
    let mut o = dst;
    let src = units.as_ptr() as *const u8;
    // UCS-2 / UCS-4: whole branch-free blocks (3 units held back: `dst` is
    // exact-sized), then the loop below for the rest and for surrogates.
    if w == 2 {
        blocks16::<T, true>(src as *const T, n, &mut o, &mut i, 3);
    } else if w == 4 {
        blocks16::<T, false>(src as *const T, n, &mut o, &mut i, 3);
    }
    // ASCII fast path: 8 bytes of input per step
    let per = 8 / w;
    let hi: u64 = match w {
        1 => 0x8080_8080_8080_8080,
        2 => 0xFF80_FF80_FF80_FF80,
        _ => 0xFFFF_FF80_FFFF_FF80,
    };
    while i < n {
        if i + per <= n {
            let x = std::ptr::read_unaligned(src.add(i * w) as *const u64);
            if x & hi == 0 {
                for k in 0..per {
                    *o.add(k) = (x >> (8 * w * k)) as u8;
                }
                o = o.add(per);
                i += per;
                continue;
            }
        }
        let c: u32 = units[i].into();
        if c < 0x80 {
            *o = c as u8;
            o = o.add(1);
        } else if c < 0x800 {
            *o = 0xC0 | (c >> 6) as u8;
            *o.add(1) = 0x80 | (c & 0x3F) as u8;
            o = o.add(2);
        } else if c < 0x10000 {
            if (0xD800..0xE000).contains(&c) {
                return Err(i);
            }
            *o = 0xE0 | (c >> 12) as u8;
            *o.add(1) = 0x80 | ((c >> 6) & 0x3F) as u8;
            *o.add(2) = 0x80 | (c & 0x3F) as u8;
            o = o.add(3);
        } else {
            *o = 0xF0 | (c >> 18) as u8;
            *o.add(1) = 0x80 | ((c >> 12) & 0x3F) as u8;
            *o.add(2) = 0x80 | ((c >> 6) & 0x3F) as u8;
            *o.add(3) = 0x80 | (c & 0x3F) as u8;
            o = o.add(4);
        }
        i += 1;
    }
    Ok(o.offset_from(dst) as usize)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_avx2_bmi1() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static T: AtomicU8 = AtomicU8::new(0);
    let mut v = T.load(Relaxed);
    if v == 0 {
        v = if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("popcnt")
        {
            2
        } else {
            1
        };
        T.store(v, Relaxed);
    }
    v == 2
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx512vbmi2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static T: AtomicU8 = AtomicU8::new(0);
    let mut v = T.load(Relaxed);
    if v == 0 {
        v = if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("popcnt")
        {
            2
        } else {
            1
        };
        T.store(v, Relaxed);
    }
    v == 2
}

#[inline(always)]
unsafe fn write_non_ascii_u32(c: u32, idx: usize, dst: *mut u8) -> Result<usize, usize> {
    if c < 0x800 {
        *dst = 0xC0 | (c >> 6) as u8;
        *dst.add(1) = 0x80 | (c & 0x3F) as u8;
        Ok(2)
    } else if c < 0x10000 {
        if (0xD800..0xE000).contains(&c) {
            return Err(idx);
        }
        *dst = 0xE0 | (c >> 12) as u8;
        *dst.add(1) = 0x80 | ((c >> 6) & 0x3F) as u8;
        *dst.add(2) = 0x80 | (c & 0x3F) as u8;
        Ok(3)
    } else {
        *dst = 0xF0 | (c >> 18) as u8;
        *dst.add(1) = 0x80 | ((c >> 12) & 0x3F) as u8;
        *dst.add(2) = 0x80 | ((c >> 6) & 0x3F) as u8;
        *dst.add(3) = 0x80 | (c & 0x3F) as u8;
        Ok(4)
    }
}

/// UTF-8 of a BMP code point that is not a surrogate, packed little-endian
/// into a `u32` (first byte lowest), and its length 1..=3. Branch-free, so a
/// loop over it vectorizes.
#[inline(always)]
fn utf8_packed_bmp(c: u32) -> (u32, u32) {
    let lo = 0x80 | (c & 0x3F);
    let p2 = (0xC0 | (c >> 6)) | (lo << 8);
    let p3 = (0xE0 | (c >> 12)) | ((0x80 | ((c >> 6) & 0x3F)) << 8) | (lo << 16);
    let p = if c < 0x80 {
        c
    } else if c < 0x800 {
        p2
    } else {
        p3
    };
    (p, 1 + (c >= 0x80) as u32 + (c >= 0x800) as u32)
}

/// `utf8_packed_bmp` for any non-surrogate scalar value (length 1..=4).
#[inline(always)]
fn utf8_packed(c: u32) -> (u32, u32) {
    let lo = 0x80 | (c & 0x3F);
    let mid = 0x80 | ((c >> 6) & 0x3F);
    let p2 = (0xC0 | (c >> 6)) | (lo << 8);
    let p3 = (0xE0 | (c >> 12)) | (mid << 8) | (lo << 16);
    let p4 = (0xF0 | (c >> 18)) | ((0x80 | ((c >> 12) & 0x3F)) << 8) | (mid << 16) | (lo << 24);
    let p = if c < 0x80 {
        c
    } else if c < 0x800 {
        p2
    } else if c < 0x10000 {
        p3
    } else {
        p4
    };
    (p, 1 + (c >= 0x80) as u32 + (c >= 0x800) as u32 + (c >= 0x10000) as u32)
}

/// UTF-8 of `N` code units with no surrogate among them, written at `o` with
/// overlapping 4-byte stores: every unit's packed bytes are computed first
/// (vectorizes), then each is stored as a `u32` at the running end, which
/// advances by that unit's length — no per-unit branch. Returns the new end;
/// up to 3 bytes past it are clobbered.
#[inline(always)]
unsafe fn block_generic<T: Copy + Into<u32>, const N: usize, const BMP: bool>(sp: *const T, mut o: *mut u8) -> *mut u8 {
    let mut p = [0u32; N];
    let mut l = [0u32; N];
    for k in 0..N {
        let c: u32 = (*sp.add(k)).into();
        let (a, b) = if BMP { utf8_packed_bmp(c) } else { utf8_packed(c) };
        p[k] = a;
        l[k] = b;
    }
    for k in 0..N {
        std::ptr::write_unaligned(o as *mut u32, p[k].to_le());
        o = o.add(l[k] as usize);
    }
    o
}

/// Whole 16-unit blocks while `i + 16 + tail <= n`: a pure-ASCII block is
/// narrowed in one pass, any other goes through `block_generic`; a block
/// holding a surrogate ends the loop with `i` at its start, for the caller's
/// scalar tail to report at its exact index. `tail` units are held back so
/// the overlapping stores stay inside an exact-sized buffer (3); 0 when the
/// buffer has slack.
#[inline(always)]
unsafe fn blocks16<T: Copy + Into<u32>, const BMP: bool>(sp: *const T, n: usize, o: &mut *mut u8, i: &mut usize, tail: usize) {
    let (mut op, mut idx) = (*o, *i);
    while idx + 16 + tail <= n {
        let s = sp.add(idx);
        let (mut any, mut sur) = (0u32, false);
        for k in 0..16 {
            let c: u32 = (*s.add(k)).into();
            any |= c;
            sur |= (c & 0xFFFF_F800) == 0xD800;
        }
        if any < 0x80 {
            for k in 0..16 {
                let c: u32 = (*s.add(k)).into();
                *op.add(k) = c as u8;
            }
            op = op.add(16);
        } else if sur {
            break;
        } else {
            op = block_generic::<T, 16, BMP>(s, op);
        }
        idx += 16;
    }
    *o = op;
    *i = idx;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1")]
unsafe fn latin1_to_utf8_avx2(sp: *const u8, n: usize, o: &mut *mut u8, i: &mut usize) {
    use std::arch::x86_64::*;
    let mut op = *o;
    let mut idx = *i;
    while idx + 32 <= n {
        let v = _mm256_loadu_si256(sp.add(idx) as *const __m256i);
        _mm256_storeu_si256(op as *mut __m256i, v);
        let m = _mm256_movemask_epi8(v) as u32;
        if m == 0 {
            op = op.add(32);
            idx += 32;
        } else {
            let tz = m.trailing_zeros() as usize;
            let c = *sp.add(idx + tz);
            *op.add(tz) = 0xC0 | (c >> 6);
            *op.add(tz + 1) = 0x80 | (c & 0x3F);
            op = op.add(tz + 2);
            idx += tz + 1;
        }
    }
    *o = op;
    *i = idx;
}

/// UCS-2 -> UTF-8 on AVX2, 32 units per step. Pure ASCII narrows with one
/// pack. A step with one or two non-ASCII units takes store-and-skip: the
/// narrowed units are stored, the first non-ASCII unit's UTF-8 is written
/// over its place, and the next step resumes just after it (sparse text like
/// English or German pays per character, not per block). Denser steps go
/// through `block_generic` per 16 units. Stops before a step that holds a
/// surrogate.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn ucs2_to_utf8_avx2(sp: *const u16, n: usize, o: &mut *mut u8, i: &mut usize) {
    use std::arch::x86_64::*;
    let (mut op, mut idx) = (*o, *i);
    let k_hi = _mm256_set1_epi16(0xFF80u16 as i16);
    let k_sm = _mm256_set1_epi16(0xF800u16 as i16);
    let k_sv = _mm256_set1_epi16(0xD800u16 as i16);
    let zero = _mm256_setzero_si256();
    while idx + 32 <= n {
        let v0 = _mm256_loadu_si256(sp.add(idx) as *const __m256i);
        let v1 = _mm256_loadu_si256(sp.add(idx + 16) as *const __m256i);
        let narrow = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(v0, v1));
        if _mm256_testz_si256(_mm256_or_si256(v0, v1), k_hi) != 0 {
            _mm256_storeu_si256(op as *mut __m256i, narrow);
            op = op.add(32);
            idx += 32;
            continue;
        }
        // two mask bits per non-ASCII unit
        let m0 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_and_si256(v0, k_hi), zero)) as u32);
        let m1 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_and_si256(v1, k_hi), zero)) as u32);
        let m = m0 as u64 | (m1 as u64) << 32;
        if m.count_ones() <= 4 {
            let tz = (m.trailing_zeros() >> 1) as usize;
            let c = *sp.add(idx + tz) as u32;
            if (c & 0xF800) == 0xD800 {
                break;
            }
            _mm256_storeu_si256(op as *mut __m256i, narrow);
            let (pk, len) = utf8_packed_bmp(c);
            std::ptr::write_unaligned(op.add(tz) as *mut u32, pk.to_le());
            op = op.add(tz + len as usize);
            idx += tz + 1;
            continue;
        }
        let s0 = _mm256_cmpeq_epi16(_mm256_and_si256(v0, k_sm), k_sv);
        let s1 = _mm256_cmpeq_epi16(_mm256_and_si256(v1, k_sm), k_sv);
        if _mm256_testz_si256(_mm256_or_si256(s0, s1), _mm256_or_si256(s0, s1)) == 0 {
            break;
        }
        op = block_generic::<u16, 16, true>(sp.add(idx), op);
        op = block_generic::<u16, 16, true>(sp.add(idx + 16), op);
        idx += 32;
    }
    *o = op;
    *i = idx;
}

/// UCS-2 -> UTF-8 on AVX-512 VBMI2, 32 units per step. Pure ASCII narrows with
/// one `VPMOVWB`. Otherwise each half of 16 units is widened to `u32` lanes,
/// every lane gets its packed UTF-8 (1-3 bytes), and one `VPCOMPRESSB` keeps
/// byte `j` of lane `k` iff `j < len(k)` (mask from two lane masks via `PDEP`),
/// leaving the half's UTF-8 contiguous in a register for a plain 64-byte store
/// (the caller reserves 64 bytes of slack; the memory form of `VPCOMPRESSB` is
/// slow on Zen 4). Stops before a block that holds a surrogate.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,bmi1,bmi2,popcnt")]
unsafe fn ucs2_to_utf8_avx512vbmi2(sp: *const u16, n: usize, o: &mut *mut u8, i: &mut usize) {
    use std::arch::x86_64::*;
    let (mut op, mut idx) = (*o, *i);
    let k_hi = _mm512_set1_epi16(0xFF80u16 as i16);
    let k_sm = _mm512_set1_epi16(0xF800u16 as i16);
    let k_sv = _mm512_set1_epi16(0xD800u16 as i16);
    let k3f = _mm512_set1_epi32(0x3F);
    let k80 = _mm512_set1_epi32(0x80);
    let kc0 = _mm512_set1_epi32(0xC0);
    let ke0 = _mm512_set1_epi32(0xE0);
    let k800 = _mm512_set1_epi32(0x800);
    while idx + 32 <= n {
        let v = _mm512_loadu_si512(sp.add(idx) as *const _);
        if _mm512_test_epi16_mask(v, k_hi) == 0 {
            _mm256_storeu_si256(op as *mut __m256i, _mm512_cvtepi16_epi8(v));
            op = op.add(32);
            idx += 32;
            continue;
        }
        if _mm512_cmpeq_epi16_mask(_mm512_and_si512(v, k_sm), k_sv) != 0 {
            break;
        }
        for h in [_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v)] {
            let c = _mm512_cvtepu16_epi32(h);
            let lo = _mm512_or_si512(_mm512_and_si512(c, k3f), k80);
            let mid = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32::<6>(c), k3f), k80);
            let p2 = _mm512_or_si512(_mm512_or_si512(_mm512_srli_epi32::<6>(c), kc0), _mm512_slli_epi32::<8>(lo));
            let p3 = _mm512_or_si512(
                _mm512_or_si512(_mm512_srli_epi32::<12>(c), ke0),
                _mm512_or_si512(_mm512_slli_epi32::<8>(mid), _mm512_slli_epi32::<16>(lo)),
            );
            let ge80 = _mm512_cmpge_epu32_mask(c, k80);
            let ge800 = _mm512_cmpge_epu32_mask(c, k800);
            let p = _mm512_mask_blend_epi32(ge80, c, _mm512_mask_blend_epi32(ge800, p2, p3));
            let keep = 0x1111_1111_1111_1111u64
                | _pdep_u64(ge80 as u64, 0x2222_2222_2222_2222)
                | _pdep_u64(ge800 as u64, 0x4444_4444_4444_4444);
            _mm512_storeu_si512(op as *mut _, _mm512_maskz_compress_epi8(keep, p));
            op = op.add(keep.count_ones() as usize);
        }
        idx += 32;
    }
    *o = op;
    *i = idx;
}

/// UCS-4 -> UTF-8 on AVX2, 16 units per step, holding back 3 units so every
/// store stays inside an exact-sized output: pure ASCII narrows with two
/// packs; one or two non-ASCII units take store-and-skip (as the UCS-2
/// kernel); denser steps go through `block_generic`. Stops before a step that
/// holds a surrogate.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn ucs4_to_utf8_avx2(sp: *const u32, n: usize, o: &mut *mut u8, i: &mut usize) {
    use std::arch::x86_64::*;
    let (mut op, mut idx) = (*o, *i);
    let k_hi = _mm256_set1_epi32(!0x7F);
    let k_sm = _mm256_set1_epi32(!0x7FF);
    let k_sv = _mm256_set1_epi32(0xD800);
    let zero = _mm256_setzero_si256();
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    while idx + 16 + 3 <= n {
        let v0 = _mm256_loadu_si256(sp.add(idx) as *const __m256i);
        let v1 = _mm256_loadu_si256(sp.add(idx + 8) as *const __m256i);
        // u32 -> u16 -> u8 (saturating; exact for ASCII), back in unit order
        let p8 = _mm256_packus_epi16(_mm256_packus_epi32(v0, v1), zero);
        // 16 bytes fit: the 19+ units left need 19+ bytes
        _mm_storeu_si128(op as *mut __m128i, _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(p8, order)));
        if _mm256_testz_si256(_mm256_or_si256(v0, v1), k_hi) != 0 {
            op = op.add(16);
            idx += 16;
            continue;
        }
        // one mask bit per non-ASCII unit, of the first half holding one
        let a0 = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, k_hi), zero))) as u32 & 0xFF;
        let (m, base) = if a0 != 0 {
            (a0, 0)
        } else {
            (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, k_hi), zero))) as u32 & 0xFF, 8)
        };
        if m.count_ones() <= 2 {
            // exact bytes (a predictable branch on one-script text)
            let tz = base + m.trailing_zeros() as usize;
            match write_non_ascii_u32(*sp.add(idx + tz), idx + tz, op.add(tz)) {
                Ok(len) => {
                    op = op.add(tz + len);
                    idx += tz + 1;
                    continue;
                }
                Err(_) => break,
            }
        }
        let s0 = _mm256_cmpeq_epi32(_mm256_and_si256(v0, k_sm), k_sv);
        let s1 = _mm256_cmpeq_epi32(_mm256_and_si256(v1, k_sm), k_sv);
        if _mm256_testz_si256(_mm256_or_si256(s0, s1), _mm256_or_si256(s0, s1)) == 0 {
            break;
        }
        op = ucs4_dense16_avx2(sp.add(idx), op);
        idx += 16;
    }
    *o = op;
    *i = idx;
}

/// `block_generic` of 16 UCS-4 units for `ucs4_to_utf8_avx2`, out of line so
/// the kernel's ASCII / sparse loop stays small.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1")]
#[inline(never)]
unsafe fn ucs4_dense16_avx2(sp: *const u32, op: *mut u8) -> *mut u8 {
    block_generic::<u32, 16, false>(sp, op)
}

/// UCS-4 -> UTF-8 on AVX-512 VBMI2, 16 units per step, holding back 3 units
/// (exact-sized output): pure ASCII narrows with one `VPMOVDB`; one or two
/// non-ASCII units take store-and-skip; denser steps are the UCS-2 kernel's
/// compress with 1-4 bytes per lane, written with a byte-masked store. Stops
/// before a step that holds a surrogate.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,bmi1,bmi2,popcnt")]
unsafe fn ucs4_to_utf8_avx512vbmi2(sp: *const u32, n: usize, o: &mut *mut u8, i: &mut usize) {
    use std::arch::x86_64::*;
    let (mut op, mut idx) = (*o, *i);
    let k3f = _mm512_set1_epi32(0x3F);
    let k80 = _mm512_set1_epi32(0x80);
    while idx + 16 + 3 <= n {
        let c = _mm512_loadu_si512(sp.add(idx) as *const _);
        // 16 bytes fit: the 19+ units left need 19+ bytes
        _mm_storeu_si128(op as *mut __m128i, _mm512_cvtepi32_epi8(c));
        let na = _mm512_test_epi32_mask(c, _mm512_set1_epi32(!0x7F));
        if na == 0 {
            op = op.add(16);
            idx += 16;
            continue;
        }
        if na.count_ones() <= 2 {
            // store-and-skip: the first non-ASCII unit over its narrowed byte
            let tz = na.trailing_zeros() as usize;
            match write_non_ascii_u32(*sp.add(idx + tz), idx + tz, op.add(tz)) {
                Ok(len) => {
                    op = op.add(tz + len);
                    idx += tz + 1;
                    continue;
                }
                Err(_) => break,
            }
        }
        if _mm512_cmpeq_epi32_mask(_mm512_and_si512(c, _mm512_set1_epi32(!0x7FF)), _mm512_set1_epi32(0xD800)) != 0 {
            break;
        }
        let lo = _mm512_or_si512(_mm512_and_si512(c, k3f), k80);
        let mid = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32::<6>(c), k3f), k80);
        let hi = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32::<12>(c), k3f), k80);
        let p2 = _mm512_or_si512(_mm512_or_si512(_mm512_srli_epi32::<6>(c), _mm512_set1_epi32(0xC0)), _mm512_slli_epi32::<8>(lo));
        let p3 = _mm512_or_si512(
            _mm512_or_si512(_mm512_srli_epi32::<12>(c), _mm512_set1_epi32(0xE0)),
            _mm512_or_si512(_mm512_slli_epi32::<8>(mid), _mm512_slli_epi32::<16>(lo)),
        );
        let p4 = _mm512_or_si512(
            _mm512_or_si512(_mm512_srli_epi32::<18>(c), _mm512_set1_epi32(0xF0)),
            _mm512_or_si512(
                _mm512_slli_epi32::<8>(hi),
                _mm512_or_si512(_mm512_slli_epi32::<16>(mid), _mm512_slli_epi32::<24>(lo)),
            ),
        );
        let ge80 = _mm512_cmpge_epu32_mask(c, k80);
        let ge800 = _mm512_cmpge_epu32_mask(c, _mm512_set1_epi32(0x800));
        let ge10k = _mm512_cmpge_epu32_mask(c, _mm512_set1_epi32(0x10000));
        let p = _mm512_mask_blend_epi32(
            ge80,
            c,
            _mm512_mask_blend_epi32(ge800, p2, _mm512_mask_blend_epi32(ge10k, p3, p4)),
        );
        let keep = 0x1111_1111_1111_1111u64
            | _pdep_u64(ge80 as u64, 0x2222_2222_2222_2222)
            | _pdep_u64(ge800 as u64, 0x4444_4444_4444_4444)
            | _pdep_u64(ge10k as u64, 0x8888_8888_8888_8888);
        let cnt = keep.count_ones();
        _mm512_mask_storeu_epi8(op as *mut i8, _bzhi_u64(u64::MAX, cnt), _mm512_maskz_compress_epi8(keep, p));
        op = op.add(cnt as usize);
        idx += 16;
    }
    *o = op;
    *i = idx;
}

/// SIMD-accelerated branch-free store-and-skip Latin-1 (`u8`) -> UTF-8 append
/// into a reusable L1/L2 Vec. Pure-ASCII 32B (AVX2) / 16B (NEON/SSE2) spans
/// copy in one vector store; spans with a non-ASCII byte keep the ASCII prefix
/// already written, emit the 2-byte UTF-8 sequence at `tz`, and resume at `tz + 1`.
#[inline]
pub(crate) fn latin1_to_utf8_append(src: &[u8], dst: &mut Vec<u8>) {
    let n = src.len();
    dst.reserve(n * 2 + 32);
    let base = dst.len();
    let sp = src.as_ptr();
    let mut o = unsafe { dst.as_mut_ptr().add(base) };
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let k80 = vdupq_n_u8(0x80);
        while i + 16 <= n {
            let v = vld1q_u8(sp.add(i));
            vst1q_u8(o, v);
            let msb = vandq_u8(v, k80);
            let lo = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(msb));
            let hi = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(msb));
            if (lo | hi) == 0 {
                o = o.add(16);
                i += 16;
            } else {
                let tz = if lo != 0 {
                    (lo.trailing_zeros() >> 3) as usize
                } else {
                    8 + (hi.trailing_zeros() >> 3) as usize
                };
                let c = *sp.add(i + tz);
                *o.add(tz) = 0xC0 | (c >> 6);
                *o.add(tz + 1) = 0x80 | (c & 0x3F);
                o = o.add(tz + 2);
                i += tz + 1;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if n >= 32 && has_avx2_bmi1() {
            latin1_to_utf8_avx2(sp, n, &mut o, &mut i);
        }
        use std::arch::x86_64::*;
        while i + 16 <= n {
            let v = _mm_loadu_si128(sp.add(i) as *const __m128i);
            _mm_storeu_si128(o as *mut __m128i, v);
            let m = _mm_movemask_epi8(v) as u32;
            if m == 0 {
                o = o.add(16);
                i += 16;
            } else {
                let tz = m.trailing_zeros() as usize;
                let c = *sp.add(i + tz);
                *o.add(tz) = 0xC0 | (c >> 6);
                *o.add(tz + 1) = 0x80 | (c & 0x3F);
                o = o.add(tz + 2);
                i += tz + 1;
            }
        }
    }
    unsafe {
        while i < n {
            let c = *sp.add(i);
            if c < 0x80 {
                *o = c;
                o = o.add(1);
            } else {
                *o = 0xC0 | (c >> 6);
                *o.add(1) = 0x80 | (c & 0x3F);
                o = o.add(2);
            }
            i += 1;
        }
        let written = o.offset_from(dst.as_ptr().add(base)) as usize;
        dst.set_len(base + written);
    }
}

/// UCS-2 -> UTF-8 on NEON, 16 units per step: pure ASCII narrows with two
/// `vmovn`; any other block (no surrogate) goes through `block_generic`
/// (vectorized packing + overlapping stores), which measured faster on M4
/// than interleaved `vst2`/`vst3` stores for uniform blocks plus a fallback.
/// Stops before a block that holds a surrogate.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn ucs2_to_utf8_neon(sp: *const u16, n: usize, o: &mut *mut u8, i: &mut usize) {
    use std::arch::aarch64::*;
    let k7f = vdupq_n_u16(0x7F);
    let k_sm = vdupq_n_u16(0xF800);
    let k_sv = vdupq_n_u16(0xD800);
    let (mut op, mut idx) = (*o, *i);
    while idx + 16 <= n {
        let v0 = vld1q_u16(sp.add(idx));
        let v1 = vld1q_u16(sp.add(idx + 8));
        // 4 bits per unit, set where it is not ASCII
        let g = vcombine_u8(vmovn_u16(vcgtq_u16(v0, k7f)), vmovn_u16(vcgtq_u16(v1, k7f)));
        let m = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(g))));
        if m.count_ones() <= 8 {
            vst1q_u8(op, vcombine_u8(vmovn_u16(v0), vmovn_u16(v1)));
            if m == 0 {
                op = op.add(16);
                idx += 16;
                continue;
            }
            // an umlaut or a quote in ASCII text: write it, go on behind it
            let tz = (m.trailing_zeros() >> 2) as usize;
            match write_non_ascii_u32(*sp.add(idx + tz) as u32, idx + tz, op.add(tz)) {
                Ok(len) => {
                    op = op.add(tz + len);
                    idx += tz + 1;
                    continue;
                }
                Err(_) => break,
            }
        }
        let sur = vorrq_u16(vceqq_u16(vandq_u16(v0, k_sm), k_sv), vceqq_u16(vandq_u16(v1, k_sm), k_sv));
        if vmaxvq_u16(sur) != 0 {
            break;
        }
        op = block_generic::<u16, 16, true>(sp.add(idx), op);
        idx += 16;
    }
    *o = op;
    *i = idx;
}

/// UCS-4 -> UTF-8 on NEON, 16 units per step, holding back 3 units (exact-
/// sized output): pure ASCII narrows; one or two non-ASCII units take
/// store-and-skip; denser steps go through `block_generic`. Stops before a
/// step that holds a surrogate.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn ucs4_to_utf8_neon(sp: *const u32, n: usize, o: &mut *mut u8, i: &mut usize) {
    use std::arch::aarch64::*;
    let (mut op, mut idx) = (*o, *i);
    let k7f = vdupq_n_u32(0x7F);
    let k_sm = vdupq_n_u32(!0x7FF);
    let k_sv = vdupq_n_u32(0xD800);
    while idx + 16 + 3 <= n {
        let v = [vld1q_u32(sp.add(idx)), vld1q_u32(sp.add(idx + 4)), vld1q_u32(sp.add(idx + 8)), vld1q_u32(sp.add(idx + 12))];
        let w0 = vcombine_u16(vqmovn_u32(v[0]), vqmovn_u32(v[1]));
        let w1 = vcombine_u16(vqmovn_u32(v[2]), vqmovn_u32(v[3]));
        let narrow = vcombine_u8(vqmovn_u16(w0), vqmovn_u16(w1));
        let all = vorrq_u32(vorrq_u32(v[0], v[1]), vorrq_u32(v[2], v[3]));
        if vmaxvq_u32(all) < 0x80 {
            vst1q_u8(op, narrow);
            op = op.add(16);
            idx += 16;
            continue;
        }
        // one byte per unit: 0xFF where non-ASCII; then 4 bits per unit
        let g0 = vcombine_u16(vmovn_u32(vcgtq_u32(v[0], k7f)), vmovn_u32(vcgtq_u32(v[1], k7f)));
        let g1 = vcombine_u16(vmovn_u32(vcgtq_u32(v[2], k7f)), vmovn_u32(vcgtq_u32(v[3], k7f)));
        let g = vcombine_u8(vmovn_u16(g0), vmovn_u16(g1));
        let m = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(g))));
        if m.count_ones() <= 8 {
            let tz = (m.trailing_zeros() >> 2) as usize;
            vst1q_u8(op, narrow);
            match write_non_ascii_u32(*sp.add(idx + tz), idx + tz, op.add(tz)) {
                Ok(len) => {
                    op = op.add(tz + len);
                    idx += tz + 1;
                    continue;
                }
                Err(_) => break,
            }
        }
        let mut sur = vdupq_n_u32(0);
        for x in v {
            sur = vorrq_u32(sur, vceqq_u32(vandq_u32(x, k_sm), k_sv));
        }
        if vmaxvq_u32(sur) != 0 {
            break;
        }
        op = block_generic::<u32, 16, false>(sp.add(idx), op);
        idx += 16;
    }
    *o = op;
    *i = idx;
}

/// Scalar UCS-2 -> UTF-8 from `i` to the end; Err(index) at a surrogate.
#[inline(always)]
unsafe fn ucs2_tail(sp: *const u16, n: usize, o: &mut *mut u8, i: &mut usize) -> Result<(), usize> {
    let (mut op, mut idx) = (*o, *i);
    while idx < n {
        let c = *sp.add(idx) as u32;
        if c < 0x80 {
            *op = c as u8;
            op = op.add(1);
        } else if c < 0x800 {
            *op = 0xC0 | (c >> 6) as u8;
            *op.add(1) = 0x80 | (c & 0x3F) as u8;
            op = op.add(2);
        } else {
            if (0xD800..0xE000).contains(&c) {
                *o = op;
                *i = idx;
                return Err(idx);
            }
            *op = 0xE0 | (c >> 12) as u8;
            *op.add(1) = 0x80 | ((c >> 6) & 0x3F) as u8;
            *op.add(2) = 0x80 | (c & 0x3F) as u8;
            op = op.add(3);
        }
        idx += 1;
    }
    *o = op;
    *i = idx;
    Ok(())
}

/// UCS-2 (`u16`) -> UTF-8 append into a reusable L1/L2 `Vec`. Whole blocks go
/// through the best block kernel available (AVX-512 VBMI2, AVX2, NEON, then
/// the portable `blocks16`), the rest unit by unit. Rejects lone surrogates
/// (`0xD800..0xE000`) with `Err(code_unit_index)`.
#[inline]
pub(crate) fn ucs2_to_utf8_append(src: &[u16], dst: &mut Vec<u8>) -> Result<(), usize> {
    let n = src.len();
    dst.reserve(n * 3 + 64);
    let base = dst.len();
    let sp = src.as_ptr();
    let mut o = unsafe { dst.as_mut_ptr().add(base) };
    let mut i = 0usize;
    unsafe {
        #[cfg(target_arch = "aarch64")]
        ucs2_to_utf8_neon(sp, n, &mut o, &mut i);
        #[cfg(target_arch = "x86_64")]
        {
            if n >= 32 && has_avx512vbmi2() {
                ucs2_to_utf8_avx512vbmi2(sp, n, &mut o, &mut i);
            } else if n >= 16 && has_avx2_bmi1() {
                ucs2_to_utf8_avx2(sp, n, &mut o, &mut i);
            }
        }
        blocks16::<u16, true>(sp, n, &mut o, &mut i, 0);
        ucs2_tail(sp, n, &mut o, &mut i)?;
        let written = o.offset_from(dst.as_ptr().add(base)) as usize;
        dst.set_len(base + written);
    }
    Ok(())
}

/// Copy `from` to `to` in main memory and not in the caches of this thread.
/// SAFETY: room for it at `to`.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn copy_past_caches(from: &[u8], to: *mut u8) {
    use std::arch::x86_64::*;
    let (n, src) = (from.len(), from.as_ptr());
    let mut i = 0;
    if to as usize % 16 == 0 {
        while i + 64 <= n {
            for k in [i, i + 16, i + 32, i + 48] {
                _mm_stream_si128(to.add(k) as *mut __m128i, _mm_loadu_si128(src.add(k) as *const __m128i));
            }
            i += 64;
        }
        // other threads read this next
        _mm_sfence();
    }
    std::ptr::copy_nonoverlapping(src.add(i), to.add(i), n - i);
}

/// [`ucs2_to_utf8_append`] into `dst`, but it never writes past its output.
/// The block kernels do, by less than `SLACK` bytes: they do not get the last
/// `SLACK` units, which are as many bytes at least.
/// SAFETY: `dst` must be valid for `utf8_len(src)` writes.
pub(crate) unsafe fn ucs2_to_utf8_ptr(src: &[u16], dst: *mut u8) -> Result<usize, usize> {
    #[allow(unused)]
    const SLACK: usize = 64;
    let (n, sp) = (src.len(), src.as_ptr());
    let (mut o, mut i) = (dst, 0usize);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512vbmi2() {
            ucs2_to_utf8_avx512vbmi2(sp, n.saturating_sub(SLACK), &mut o, &mut i);
        } else if has_avx2_bmi1() {
            ucs2_to_utf8_avx2(sp, n.saturating_sub(SLACK), &mut o, &mut i);
        }
    }
    #[cfg(target_arch = "aarch64")]
    ucs2_to_utf8_neon(sp, n.saturating_sub(SLACK), &mut o, &mut i);
    blocks16::<u16, true>(sp, n, &mut o, &mut i, 3);
    ucs2_tail(sp, n, &mut o, &mut i)?;
    Ok(o.offset_from(dst) as usize)
}

/// UCS-4 (`u32`) -> UTF-8 writer into `dst`: whole blocks through AVX-512
/// VBMI2, AVX2 or the portable `blocks16` (auto-vectorized NEON on ARM64),
/// the rest unit by unit. Never writes past its output.
/// SAFETY: `dst` must be valid for `utf8_len(src)` writes.
#[inline]
pub(crate) unsafe fn ucs4_to_utf8_ptr(src: &[u32], dst: *mut u8) -> Result<usize, usize> {
    let n = src.len();
    let sp = src.as_ptr();
    let mut o = dst;
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && has_avx512vbmi2() {
            ucs4_to_utf8_avx512vbmi2(sp, n, &mut o, &mut i);
        } else if n >= 19 && has_avx2_bmi1() {
            ucs4_to_utf8_avx2(sp, n, &mut o, &mut i);
        }
    }
    #[cfg(target_arch = "aarch64")]
    ucs4_to_utf8_neon(sp, n, &mut o, &mut i);
    blocks16::<u32, false>(sp, n, &mut o, &mut i, 3);
    while i < n {
        let c = *sp.add(i);
        if c < 0x80 {
            *o = c as u8;
            o = o.add(1);
        } else {
            let w = write_non_ascii_u32(c, i, o)?;
            o = o.add(w);
        }
        i += 1;
    }
    Ok(o.offset_from(dst) as usize)
}

/// UCS-4 (`u32`) -> UTF-8 append into a Vec (see `ucs4_to_utf8_ptr`).
#[inline]
pub(crate) fn ucs4_to_utf8_append(src: &[u32], dst: &mut Vec<u8>) -> Result<(), usize> {
    let n = src.len();
    if n == 0 {
        return Ok(());
    }
    dst.reserve(n * 4 + 32);
    let base = dst.len();
    unsafe {
        let w = ucs4_to_utf8_ptr(src, dst.as_mut_ptr().add(base))?;
        dst.set_len(base + w);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// UTF-8 -> Latin-1 / UCS-2 (filling a fresh `str` of a known kind)
// ---------------------------------------------------------------------------
//
// AVX-512 VBMI2: every byte position's code point is computed as if a
// character started there (from it and the next two bytes), then one
// `VPCOMPRESS` keeps only the real character starts, in order. A block may
// begin inside a character (its continuation bytes are not starts, so they
// are skipped) and a character may run past a block's end (finished from the
// lookahead bytes), so blocks are cut anywhere — no carry between them.
// Elsewhere the scalar loop stays: a branch-free per-position version (stores
// at an output end that advances only at starts) measured 2-4x slower on M4,
// spending a store on every continuation byte.

/// UTF-8 -> UCS-2 on AVX-512 VBMI2, 32 bytes per step (`i + 34 <= n`): bytes
/// widened to 16-bit lanes at offsets 0, 1, 2 give every position's code
/// point; `VPCOMPRESSW` keeps the character starts; a masked store writes
/// exactly them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,bmi1,bmi2,popcnt")]
unsafe fn utf8_to_ucs2_avx512vbmi2(p: *const u8, n: usize, dst: *mut u16, i: &mut usize, o: &mut usize) {
    use std::arch::x86_64::*;
    let (mut ii, mut oo) = (*i, *o);
    let k1f = _mm512_set1_epi16(0x1F);
    let k3f = _mm512_set1_epi16(0x3F);
    let k80 = _mm512_set1_epi16(0x80);
    let kc0 = _mm512_set1_epi16(0xC0);
    let ke0 = _mm512_set1_epi16(0xE0);
    while ii + 34 <= n {
        let r0 = _mm256_loadu_si256(p.add(ii) as *const __m256i);
        let b0 = _mm512_cvtepu8_epi16(r0);
        if _mm256_movemask_epi8(r0) == 0 {
            _mm512_storeu_si512(dst.add(oo) as *mut _, b0);
            oo += 32;
            ii += 32;
            continue;
        }
        let b1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p.add(ii + 1) as *const __m256i));
        let b2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p.add(ii + 2) as *const __m256i));
        let t1 = _mm512_and_si512(b1, k3f);
        let c2 = _mm512_or_si512(_mm512_slli_epi16::<6>(_mm512_and_si512(b0, k1f)), t1);
        // (b0 << 12) in a 16-bit lane keeps exactly b0's low 4 bits
        let c3 = _mm512_or_si512(
            _mm512_or_si512(_mm512_slli_epi16::<12>(b0), _mm512_slli_epi16::<6>(t1)),
            _mm512_and_si512(b2, k3f),
        );
        let lt80 = _mm512_cmplt_epu16_mask(b0, k80);
        let lte0 = _mm512_cmplt_epu16_mask(b0, ke0);
        let cp = _mm512_mask_blend_epi16(lt80, _mm512_mask_blend_epi16(lte0, c3, c2), b0);
        let starts = _mm512_cmpneq_epi16_mask(_mm512_and_si512(b0, kc0), k80);
        let cnt = starts.count_ones();
        _mm512_mask_storeu_epi16(dst.add(oo) as *mut i16, _bzhi_u32(u32::MAX, cnt), _mm512_maskz_compress_epi16(starts, cp));
        oo += cnt as usize;
        ii += 32;
    }
    *i = ii;
    *o = oo;
}

/// UTF-8 -> Latin-1 on AVX-512 VBMI2, 64 bytes per step (`i + 65 <= n`):
/// a lead (`0xC2` / `0xC3`) and its continuation give `(lead << 6) | (cont &
/// 0x3F)`; `VPCOMPRESSB` keeps the character starts; a masked store writes
/// exactly them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,bmi1,bmi2,popcnt")]
unsafe fn utf8_to_latin1_avx512vbmi2(p: *const u8, n: usize, dst: *mut u8, i: &mut usize, o: &mut usize) {
    use std::arch::x86_64::*;
    let (mut ii, mut oo) = (*i, *o);
    let kc0 = _mm512_set1_epi8(0xC0u8 as i8);
    let k3f = _mm512_set1_epi8(0x3F);
    while ii + 65 <= n {
        let v0 = _mm512_loadu_si512(p.add(ii) as *const _);
        let hi = _mm512_movepi8_mask(v0);
        if hi == 0 {
            _mm512_storeu_si512(dst.add(oo) as *mut _, v0);
            oo += 64;
            ii += 64;
            continue;
        }
        let v1 = _mm512_loadu_si512(p.add(ii + 1) as *const _);
        let lead = _mm512_cmpge_epu8_mask(v0, kc0);
        // 16-bit shift, then keep bits 6-7 of each byte: (byte & 3) << 6
        let c2 = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16::<6>(v0), kc0), _mm512_and_si512(v1, k3f));
        let cp = _mm512_mask_blend_epi8(lead, v0, c2);
        let starts = !hi | lead;
        let cnt = starts.count_ones();
        _mm512_mask_storeu_epi8(dst.add(oo) as *mut i8, _bzhi_u64(u64::MAX, cnt), _mm512_maskz_compress_epi8(starts, cp));
        oo += cnt as usize;
        ii += 64;
    }
    *i = ii;
    *o = oo;
}

/// Valid UTF-8 whose code points are all `< 0x100` -> Latin-1 at `dst`;
/// returns the number of characters. Writes exactly `dst[..chars]`.
pub(crate) unsafe fn utf8_to_latin1(src: &[u8], dst: *mut u8) -> usize {
    let (n, p) = (src.len(), src.as_ptr());
    #[allow(unused_mut)]
    let (mut i, mut o) = (0usize, 0usize);
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 65 && has_avx512vbmi2() {
            utf8_to_latin1_avx512vbmi2(p, n, dst, &mut i, &mut o);
            while i < n && (*p.add(i) & 0xC0) == 0x80 {
                i += 1; // the rest of a character the blocks finished
            }
        }
    }
    utf8_to_latin1_scalar(p, n, dst, i, o)
}

/// The scalar UTF-8 -> Latin-1 loop from a character start `i` (8 ASCII
/// bytes per step where it can).
#[inline(always)]
unsafe fn utf8_to_latin1_scalar(p: *const u8, n: usize, dst: *mut u8, mut i: usize, mut o: usize) -> usize {
    while i < n {
        if i + 8 <= n {
            let w = (p.add(i) as *const u64).read_unaligned();
            if w & 0x8080_8080_8080_8080 == 0 {
                (dst.add(o) as *mut u64).write_unaligned(w);
                i += 8;
                o += 8;
                continue;
            }
        }
        let b = *p.add(i);
        if b < 0x80 {
            *dst.add(o) = b;
            i += 1;
        } else {
            // lead 0xC2 / 0xC3: its low 2 bits are the top 2 bits of the char
            *dst.add(o) = (b << 6) | (*p.add(i + 1) & 0x3F);
            i += 2;
        }
        o += 1;
    }
    o
}

/// Valid UTF-8 whose code points are all `< 0x10000` -> UCS-2 at `dst`;
/// returns the number of characters. Writes exactly `dst[..chars]`.
pub(crate) unsafe fn utf8_to_ucs2(src: &[u8], dst: *mut u16) -> usize {
    let (n, p) = (src.len(), src.as_ptr());
    #[allow(unused_mut)]
    let (mut i, mut o) = (0usize, 0usize);
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 34 && has_avx512vbmi2() {
            utf8_to_ucs2_avx512vbmi2(p, n, dst, &mut i, &mut o);
            while i < n && (*p.add(i) & 0xC0) == 0x80 {
                i += 1; // the rest of a character the blocks finished
            }
        }
    }
    utf8_to_ucs2_scalar(p, n, dst, i, o)
}

/// The scalar UTF-8 -> UCS-2 loop from a character start `i` (ASCII runs 8
/// bytes per step).
#[inline(always)]
unsafe fn utf8_to_ucs2_scalar(p: *const u8, n: usize, dst: *mut u16, mut i: usize, mut o: usize) -> usize {
    while i < n {
        let b = *p.add(i);
        if b < 0x80 {
            while i + 8 <= n {
                let w = (p.add(i) as *const u64).read_unaligned();
                if w & 0x8080_8080_8080_8080 != 0 {
                    break;
                }
                for (k, &x) in w.to_le_bytes().iter().enumerate() {
                    *dst.add(o + k) = x as u16;
                }
                i += 8;
                o += 8;
            }
            while i < n && *p.add(i) < 0x80 {
                *dst.add(o) = *p.add(i) as u16;
                i += 1;
                o += 1;
            }
            continue;
        }
        if b < 0xE0 {
            *dst.add(o) = ((b as u16 & 0x1F) << 6) | (*p.add(i + 1) as u16 & 0x3F);
            i += 2;
        } else {
            *dst.add(o) = ((b as u16 & 0x0F) << 12) | ((*p.add(i + 1) as u16 & 0x3F) << 6) | (*p.add(i + 2) as u16 & 0x3F);
            i += 3;
        }
        o += 1;
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ucs4_simd_matches_scalar_all_cases() {
        // Pure ASCII across every alignment/tail length 0..65
        for len in 0..=65 {
            let src: Vec<u32> = (0..len).map(|i| 0x20 + (i as u32 % 95)).collect();
            let mut got = Vec::new();
            ucs4_to_utf8_append(&src, &mut got).unwrap();
            let mut exp = vec![0u8; utf8_len(&src)];
            let w = unsafe { units_to_utf8(&src, exp.as_mut_ptr()) }.unwrap();
            assert_eq!(w, exp.len());
            assert_eq!(got, exp, "ascii len={len}");
            // Also verify exact-sized ucs4_to_utf8_ptr (no spare padding)
            let mut exact = vec![0u8; exp.len()];
            let w2 = unsafe { ucs4_to_utf8_ptr(&src, exact.as_mut_ptr()) }.unwrap();
            assert_eq!(w2, exp.len());
            assert_eq!(exact, exp, "exact ptr len={len}");
        }
        // Mixed German + CJK + 4-byte emoji across SIMD lanes
        let sample = "The quick brown fox jumps over Über-straße — café 日本語 🚀🎉! ".repeat(17);
        let src: Vec<u32> = sample.chars().map(|c| c as u32).collect();
        let mut got = Vec::new();
        ucs4_to_utf8_append(&src, &mut got).unwrap();
        assert_eq!(got, sample.as_bytes());
        let mut exact = vec![0u8; utf8_len(&src)];
        let w = unsafe { ucs4_to_utf8_ptr(&src, exact.as_mut_ptr()) }.unwrap();
        assert_eq!(&exact[..w], sample.as_bytes());
        // Surrogate rejection at every lane position 0..33
        for pos in 0..=33 {
            let mut bad = vec![b'a' as u32; 40];
            bad[pos] = 0xD800 + (pos as u32 % 0x800);
            let mut dst = Vec::new();
            assert_eq!(ucs4_to_utf8_append(&bad, &mut dst), Err(pos), "surrogate at {pos}");
            let mut exact_buf = vec![0u8; utf8_len(&bad)];
            assert_eq!(unsafe { ucs4_to_utf8_ptr(&bad, exact_buf.as_mut_ptr()) }, Err(pos));
        }
    }

    /// Both UCS-2 paths (append + exact-sized pointer writer) against std's
    /// encoder: random runs of ASCII / 2-byte / 3-byte / surrogate units in
    /// every block alignment, so all-2-byte / all-3-byte / mixed 8-unit blocks
    /// and the surrogate rejection inside a "uniform" 3-byte block all occur.
    #[test]
    fn ucs2_paths_match_std_random() {
        let mut rng = 0x2545F4914F6CDD1Du64;
        let mut next = |m: u32| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % m as u64) as u32
        };
        for _ in 0..200_000 {
            let n = next(70) as usize;
            let mode = next(6);
            let mut src: Vec<u16> = Vec::with_capacity(n);
            for _ in 0..n {
                let class = if mode < 3 { mode } else { next(3) };
                let c = match class {
                    0 => 0x20 + next(0x5F),
                    1 => 0x80 + next(0x780),
                    _ => {
                        let c = 0x800 + next(0xF800);
                        if (0xD800..0xE000).contains(&c) { c + 0x800 } else { c }
                    }
                };
                src.push(c as u16);
            }
            // occasionally plant a lone surrogate
            let sur = if n > 0 && next(5) == 0 {
                let p = next(n as u32) as usize;
                src[p] = (0xD800 + next(0x800)) as u16;
                Some(p)
            } else {
                None
            };
            let mut got = Vec::new();
            let r = ucs2_to_utf8_append(&src, &mut got);
            let mut exact = vec![0u8; utf8_len(&src)];
            let r2 = unsafe { units_to_utf8(&src, exact.as_mut_ptr()) };
            match sur {
                Some(p) => {
                    assert_eq!(r, Err(p), "{src:x?}");
                    assert_eq!(r2, Err(p), "{src:x?}");
                }
                None => {
                    let want = String::from_utf16(&src).unwrap();
                    assert_eq!(r, Ok(()));
                    assert_eq!(got, want.as_bytes(), "{src:x?}");
                    assert_eq!(r2, Ok(want.len()));
                    assert_eq!(exact, want.as_bytes(), "{src:x?}");
                }
            }
        }
    }

    /// `ucs2_to_utf8_ptr` stays inside a buffer of the exact size: several
    /// threads write next to each other. And the length is right for more units
    /// than a 16-bit sum can hold.
    #[test]
    fn ucs2_ptr_stays_inside() {
        let mut rng = 0x9E3779B97F4A7C15u64;
        let mut next = |m: u32| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % m as u64) as u32
        };
        for round in 0..60_000 {
            let n = next(if round % 3 == 0 { 700 } else { 140 }) as usize;
            // one kind of character, mixed, or a few others among ASCII
            let mode = next(5);
            let mut src: Vec<u16> = (0..n)
                .map(|_| match if mode < 3 { mode } else if mode == 3 { next(3) } else { (next(40) == 0) as u32 * 2 } {
                    0 => 0x20 + next(0x5F) as u16,
                    1 => 0x80 + next(0x780) as u16,
                    _ => 0x800 + next(0xD000) as u16,
                })
                .collect();
            let len = utf8_len(&src);
            assert_eq!(len, String::from_utf16(&src).unwrap().len());
            let mut buf = vec![0xAAu8; len + 128];
            assert_eq!(unsafe { ucs2_to_utf8_ptr(&src, buf.as_mut_ptr()) }, Ok(len));
            assert_eq!(&buf[..len], String::from_utf16(&src).unwrap().as_bytes(), "{src:x?}");
            assert!(buf[len..].iter().all(|&b| b == 0xAA), "{n} {mode}");
            if n > 0 {
                let p = next(n as u32) as usize;
                src[p] = 0xD800 + next(0x800) as u16;
                buf.fill(0xAA);
                let len = utf8_len(&src);
                assert_eq!(unsafe { ucs2_to_utf8_ptr(&src, buf.as_mut_ptr()) }, Err(p));
                assert!(buf[len..].iter().all(|&b| b == 0xAA));
            }
        }
        for n in [255usize, 256, 16_383, 16_384, 16_385, 100_000] {
            assert_eq!(utf8_len(&vec![0xFFFDu16; n]), 3 * n);
            assert_eq!(utf8_len(&vec![0x10FFFFu32; n]), 4 * n);
            assert_eq!(utf8_len(&vec![0xE9u8; n]), 2 * n);
            assert_eq!(utf8_len(&vec![0x7Fu16; n]), n);
        }
    }

    /// Block kernels available on this CPU: 0 portable only, 2 AVX2,
    /// 4 AVX-512 VBMI2, 8 NEON.
    fn kernels() -> Vec<u8> {
        #[allow(unused_mut)]
        let mut k = vec![0u8];
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_bmi1() {
                k.push(2);
            }
            if has_avx512vbmi2() {
                k.push(4);
            }
        }
        #[cfg(target_arch = "aarch64")]
        k.push(8);
        k
    }

    /// UCS-2 through one block kernel, then the portable blocks and the tail.
    fn ucs2_via(kernel: u8, src: &[u16]) -> Result<Vec<u8>, usize> {
        let n = src.len();
        let mut dst: Vec<u8> = Vec::with_capacity(n * 3 + 64);
        let sp = src.as_ptr();
        let mut o = dst.as_mut_ptr();
        let mut i = 0usize;
        unsafe {
            match kernel {
                #[cfg(target_arch = "x86_64")]
                2 => ucs2_to_utf8_avx2(sp, n, &mut o, &mut i),
                #[cfg(target_arch = "x86_64")]
                4 => ucs2_to_utf8_avx512vbmi2(sp, n, &mut o, &mut i),
                #[cfg(target_arch = "aarch64")]
                8 => ucs2_to_utf8_neon(sp, n, &mut o, &mut i),
                _ => {}
            }
            blocks16::<u16, true>(sp, n, &mut o, &mut i, 0);
            ucs2_tail(sp, n, &mut o, &mut i)?;
            dst.set_len(o.offset_from(dst.as_ptr()) as usize);
        }
        Ok(dst)
    }

    /// UCS-4 through one block kernel into an exact-sized buffer followed by
    /// canary bytes (which must survive), then the portable blocks and tail.
    fn ucs4_via(kernel: u8, src: &[u32]) -> Result<Vec<u8>, usize> {
        let n = src.len();
        let exact = utf8_len(src);
        let mut buf = vec![0xA5u8; exact + 64];
        let sp = src.as_ptr();
        let mut o = buf.as_mut_ptr();
        let mut i = 0usize;
        unsafe {
            match kernel {
                #[cfg(target_arch = "x86_64")]
                2 if n >= 19 => ucs4_to_utf8_avx2(sp, n, &mut o, &mut i),
                #[cfg(target_arch = "x86_64")]
                4 => ucs4_to_utf8_avx512vbmi2(sp, n, &mut o, &mut i),
                #[cfg(target_arch = "aarch64")]
                8 => ucs4_to_utf8_neon(sp, n, &mut o, &mut i),
                _ => {}
            }
            blocks16::<u32, false>(sp, n, &mut o, &mut i, 3);
            while i < n {
                let c = *sp.add(i);
                if c < 0x80 {
                    *o = c as u8;
                    o = o.add(1);
                } else {
                    let w = write_non_ascii_u32(c, i, o)?;
                    o = o.add(w);
                }
                i += 1;
            }
            assert_eq!(o.offset_from(buf.as_ptr()) as usize, exact);
        }
        assert!(buf[exact..].iter().all(|&b| b == 0xA5), "kernel {kernel} wrote past its output");
        buf.truncate(exact);
        Ok(buf)
    }

    /// Random text of one shape: 0 ASCII, 1 Cyrillic-like words, 2 CJK-like,
    /// 3 any mix, 4 mostly ASCII with sparse Latin-1 / 3-byte punctuation,
    /// 5 with 4-byte characters (UCS-4 only).
    fn rand_units(next: &mut impl FnMut(u32) -> u32, n: usize, shape: u32) -> Vec<u32> {
        (0..n)
            .map(|_| match shape {
                0 => 0x20 + next(0x5F),
                1 => {
                    if next(7) == 0 {
                        b" .,-\n"[next(5) as usize] as u32
                    } else {
                        0x400 + next(0x60)
                    }
                }
                2 => {
                    if next(9) == 0 {
                        0x20 + next(0x5F)
                    } else {
                        0x4E00 + next(0x5200)
                    }
                }
                4 => match next(40) {
                    0 => 0xC0 + next(0x40),
                    1 => 0x2013 + next(0x10),
                    _ => 0x20 + next(0x5F),
                },
                5 => match next(4) {
                    0 => 0x20 + next(0x5F),
                    1 => 0x80 + next(0x780),
                    2 => 0xE000 + next(0x2000),
                    _ => 0x10000 + next(0x100000),
                },
                _ => match next(3) {
                    0 => 0x20 + next(0x5F),
                    1 => 0x80 + next(0x780),
                    _ => {
                        let c = 0x800 + next(0xF800);
                        if (0xD800..0xE000).contains(&c) {
                            c + 0x800
                        } else {
                            c
                        }
                    }
                },
            })
            .collect()
    }

    /// Every block kernel this CPU has, alone and followed by the portable
    /// blocks and the scalar tail, against std's encoder on random text of
    /// each shape and length (0..400, sometimes ~3000), with lone surrogates
    /// planted (Err must name the first one).
    #[test]
    fn utf16_kernels_match_std() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |m: u32| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % m as u64) as u32
        };
        let ks = kernels();
        eprintln!("utf8 block kernels tested: {ks:?}");
        for it in 0..60_000u32 {
            let n = if it % 97 == 0 { 2000 + next(2000) as usize } else { next(400) as usize };
            let shape = next(6);
            let mut u = rand_units(&mut next, n, if shape == 5 { 3 } else { shape });
            let mut first_sur = None;
            if n > 0 && next(4) == 0 {
                for _ in 0..1 + next(2) {
                    let p = next(n as u32) as usize;
                    u[p] = 0xD800 + next(0x800);
                    first_sur = Some(first_sur.map_or(p, |q: usize| q.min(p)));
                }
            }
            let src: Vec<u16> = u.iter().map(|&c| c as u16).collect();
            let want = first_sur.map_or_else(|| Ok(String::from_utf16(&src).unwrap().into_bytes()), Err);
            for &k in &ks {
                assert_eq!(ucs2_via(k, &src), want, "ucs2 kernel {k} shape {shape} n {n}");
            }
            let mut got = Vec::new();
            let r = ucs2_to_utf8_append(&src, &mut got).map(|_| got);
            assert_eq!(r, want, "ucs2_to_utf8_append shape {shape} n {n}");
            // the same text (plus 4-byte characters) as UCS-4
            let mut u4 = if shape == 5 { rand_units(&mut next, n, 5) } else { u.clone() };
            if shape == 5 {
                if let Some(p) = first_sur {
                    u4[p] = 0xD800 + next(0x800);
                    for c in u4[..p].iter_mut() {
                        if (0xD800..0xE000).contains(c) {
                            *c = 0x41;
                        }
                    }
                }
            }
            let want4: Result<Vec<u8>, usize> = match u4.iter().position(|c| (0xD800..0xE000).contains(c)) {
                Some(p) => Err(p),
                None => Ok(u4.iter().map(|&c| char::from_u32(c).unwrap()).collect::<String>().into_bytes()),
            };
            for &k in &ks {
                assert_eq!(ucs4_via(k, &u4), want4, "ucs4 kernel {k} shape {shape} n {n}");
            }
            let mut exact = vec![0u8; utf8_len(&u4)];
            let r4 = unsafe { ucs4_to_utf8_ptr(&u4, exact.as_mut_ptr()) }.map(|w| exact[..w].to_vec());
            assert_eq!(r4, want4, "ucs4_to_utf8_ptr shape {shape} n {n}");
            // exact-sized generic writer, with canaries after the output
            let e2 = utf8_len(&src);
            let mut c2 = vec![0xA5u8; e2 + 64];
            let r2 = unsafe { units_to_utf8(&src, c2.as_mut_ptr()) }.map(|w| c2[..w].to_vec());
            assert_eq!(r2, want, "units_to_utf8 u16 shape {shape} n {n}");
            assert!(c2[e2..].iter().all(|&b| b == 0xA5), "units_to_utf8 u16 wrote past its output");
            let e4 = utf8_len(&u4);
            let mut c4 = vec![0xA5u8; e4 + 64];
            let r4b = unsafe { units_to_utf8(&u4, c4.as_mut_ptr()) }.map(|w| c4[..w].to_vec());
            assert_eq!(r4b, want4, "units_to_utf8 u32 shape {shape} n {n}");
            assert!(c4[e4..].iter().all(|&b| b == 0xA5), "units_to_utf8 u32 wrote past its output");
        }
    }

    // The UCS-2 encoder before round 21 (store-and-skip), a benchmark baseline.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1")]
    unsafe fn old_ucs2_to_utf8_avx2(sp: *const u16, n: usize, o: &mut *mut u8, i: &mut usize) -> Result<(), usize> {
        use std::arch::x86_64::*;
        let k_hi = _mm256_set1_epi16(0xFF80u16 as i16);
        let zero = _mm256_setzero_si256();
        let mut op = *o;
        let mut idx = *i;
        while idx + 32 <= n {
            let v0 = _mm256_loadu_si256(sp.add(idx) as *const __m256i);
            let v1 = _mm256_loadu_si256(sp.add(idx + 16) as *const __m256i);
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(v0, v1));
            _mm256_storeu_si256(op as *mut __m256i, packed);
            if _mm256_testz_si256(_mm256_or_si256(v0, v1), k_hi) != 0 {
                op = op.add(32);
                idx += 32;
            } else {
                let c0 = _mm256_cmpeq_epi16(_mm256_and_si256(v0, k_hi), zero);
                let m0 = _mm256_movemask_epi8(c0) as u32;
                let tz = if m0 != u32::MAX {
                    ((!m0).trailing_zeros() >> 1) as usize
                } else {
                    let c1 = _mm256_cmpeq_epi16(_mm256_and_si256(v1, k_hi), zero);
                    let m1 = _mm256_movemask_epi8(c1) as u32;
                    16 + ((!m1).trailing_zeros() >> 1) as usize
                };
                let c = *sp.add(idx + tz) as u32;
                if c < 0x800 {
                    *op.add(tz) = 0xC0 | (c >> 6) as u8;
                    *op.add(tz + 1) = 0x80 | (c & 0x3F) as u8;
                    op = op.add(tz + 2);
                } else {
                    if (0xD800..0xE000).contains(&c) {
                        return Err(idx + tz);
                    }
                    *op.add(tz) = 0xE0 | (c >> 12) as u8;
                    *op.add(tz + 1) = 0x80 | ((c >> 6) & 0x3F) as u8;
                    *op.add(tz + 2) = 0x80 | (c & 0x3F) as u8;
                    op = op.add(tz + 3);
                }
                idx += tz + 1;
            }
        }
        *o = op;
        *i = idx;
        Ok(())
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn old_ucs2_block8_neon(v: std::arch::aarch64::uint16x8_t, o: &mut *mut u8) -> bool {
        use std::arch::aarch64::*;
        let mn = vminvq_u16(v);
        let mx = vmaxvq_u16(v);
        if mn >= 0x800 {
            // reject surrogates 0xD800..0xE000 (the scalar path reports them)
            let sur = vceqq_u16(vandq_u16(v, vdupq_n_u16(0xF800)), vdupq_n_u16(0xD800));
            if vmaxvq_u16(sur) != 0 {
                return false;
            }
            let b0 = vmovn_u16(vorrq_u16(vshrq_n_u16::<12>(v), vdupq_n_u16(0xE0)));
            let b1 = vmovn_u16(vorrq_u16(vandq_u16(vshrq_n_u16::<6>(v), vdupq_n_u16(0x3F)), vdupq_n_u16(0x80)));
            let b2 = vmovn_u16(vorrq_u16(vandq_u16(v, vdupq_n_u16(0x3F)), vdupq_n_u16(0x80)));
            vst3_u8(*o, uint8x8x3_t(b0, b1, b2));
            *o = o.add(24);
            true
        } else if mn >= 0x80 && mx < 0x800 {
            let b0 = vmovn_u16(vorrq_u16(vshrq_n_u16::<6>(v), vdupq_n_u16(0xC0)));
            let b1 = vmovn_u16(vorrq_u16(vandq_u16(v, vdupq_n_u16(0x3F)), vdupq_n_u16(0x80)));
            vst2_u8(*o, uint8x8x2_t(b0, b1));
            *o = o.add(16);
            true
        } else {
            false
        }
    }

    fn old_ucs2_to_utf8_append(src: &[u16], dst: &mut Vec<u8>) -> Result<(), usize> {
        let n = src.len();
        dst.reserve(n * 3 + 32);
        let base = dst.len();
        let sp = src.as_ptr();
        let mut o = unsafe { dst.as_mut_ptr().add(base) };
        let mut i = 0usize;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let k_hi = vdupq_n_u16(0xFF80);
            while i + 16 <= n {
                let v0 = vld1q_u16(sp.add(i));
                let v1 = vld1q_u16(sp.add(i + 8));
                let packed = vcombine_u8(vmovn_u16(v0), vmovn_u16(v1));
                vst1q_u8(o, packed);
                let m0 = vtstq_u16(v0, k_hi);
                let m1 = vtstq_u16(v1, k_hi);
                let mm = vcombine_u8(vmovn_u16(m0), vmovn_u16(m1));
                let lo = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(mm));
                let hi = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(mm));
                if (lo | hi) == 0 {
                    o = o.add(16);
                    i += 16;
                } else if lo == u64::MAX && old_ucs2_block8_neon(v0, &mut o) {
                    // all 8 units 2-byte or all 3-byte (CJK/Cyrillic runs): one
                    // interleaved vst2/vst3 instead of 8 single-char iterations
                    i += 8;
                } else {
                    let tz = if lo != 0 {
                        (lo.trailing_zeros() >> 3) as usize
                    } else {
                        8 + (hi.trailing_zeros() >> 3) as usize
                    };
                    let c = *sp.add(i + tz) as u32;
                    if c < 0x800 {
                        *o.add(tz) = 0xC0 | (c >> 6) as u8;
                        *o.add(tz + 1) = 0x80 | (c & 0x3F) as u8;
                        o = o.add(tz + 2);
                    } else {
                        if (0xD800..0xE000).contains(&c) {
                            return Err(i + tz);
                        }
                        *o.add(tz) = 0xE0 | (c >> 12) as u8;
                        *o.add(tz + 1) = 0x80 | ((c >> 6) & 0x3F) as u8;
                        *o.add(tz + 2) = 0x80 | (c & 0x3F) as u8;
                        o = o.add(tz + 3);
                    }
                    i += tz + 1;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            if n >= 32 && has_avx2_bmi1() {
                old_ucs2_to_utf8_avx2(sp, n, &mut o, &mut i)?;
            }
            use std::arch::x86_64::*;
            let k_hi = _mm_set1_epi16(0xFF80u16 as i16);
            let zero = _mm_setzero_si128();
            while i + 16 <= n {
                let v0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let v1 = _mm_loadu_si128(sp.add(i + 8) as *const __m128i);
                _mm_storeu_si128(o as *mut __m128i, _mm_packus_epi16(v0, v1));
                let m0 = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(v0, k_hi), zero)) as u32;
                let m1 = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(v1, k_hi), zero)) as u32;
                let bad = !(m0 | (m1 << 16));
                if bad == 0 {
                    o = o.add(16);
                    i += 16;
                } else {
                    let tz = (bad.trailing_zeros() >> 1) as usize;
                    let c = *sp.add(i + tz) as u32;
                    if c < 0x800 {
                        *o.add(tz) = 0xC0 | (c >> 6) as u8;
                        *o.add(tz + 1) = 0x80 | (c & 0x3F) as u8;
                        o = o.add(tz + 2);
                    } else {
                        if (0xD800..0xE000).contains(&c) {
                            return Err(i + tz);
                        }
                        *o.add(tz) = 0xE0 | (c >> 12) as u8;
                        *o.add(tz + 1) = 0x80 | ((c >> 6) & 0x3F) as u8;
                        *o.add(tz + 2) = 0x80 | (c & 0x3F) as u8;
                        o = o.add(tz + 3);
                    }
                    i += tz + 1;
                }
            }
        }
        unsafe {
            while i < n {
                let c = *sp.add(i) as u32;
                if c < 0x80 {
                    *o = c as u8;
                    o = o.add(1);
                } else if c < 0x800 {
                    *o = 0xC0 | (c >> 6) as u8;
                    *o.add(1) = 0x80 | (c & 0x3F) as u8;
                    o = o.add(2);
                } else {
                    if (0xD800..0xE000).contains(&c) {
                        return Err(i);
                    }
                    *o = 0xE0 | (c >> 12) as u8;
                    *o.add(1) = 0x80 | ((c >> 6) & 0x3F) as u8;
                    *o.add(2) = 0x80 | (c & 0x3F) as u8;
                    o = o.add(3);
                }
                i += 1;
            }
            let written = o.offset_from(dst.as_ptr().add(base)) as usize;
            dst.set_len(base + written);
        }
        Ok(())
    }

    // The UCS-4 writer before round 21 (store-and-skip), a benchmark baseline.
    #[cfg(target_arch = "x86_64")]
    fn old_has_avx512f() -> bool {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("bmi1")
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn old_ucs4_to_utf8_avx512f(sp: *const u32, n: usize, o: &mut *mut u8, i: &mut usize) -> Result<(), usize> {
        use std::arch::x86_64::*;
        let k_hi = _mm512_set1_epi32(!0x7F_u32 as i32);
        let mut op = *o;
        let mut idx = *i;
        while idx + 16 <= n {
            let v = _mm512_loadu_si512(sp.add(idx) as *const __m512i);
            _mm_storeu_si128(op as *mut __m128i, _mm512_cvtepi32_epi8(v));
            let m = _mm512_test_epi32_mask(v, k_hi);
            if m == 0 {
                op = op.add(16);
                idx += 16;
            } else {
                let tz = m.trailing_zeros() as usize;
                let c = *sp.add(idx + tz);
                let w = write_non_ascii_u32(c, idx + tz, op.add(tz))?;
                op = op.add(tz + w);
                idx += tz + 1;
            }
        }
        *o = op;
        *i = idx;
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1")]
    unsafe fn old_ucs4_to_utf8_avx2(sp: *const u32, n: usize, o: &mut *mut u8, i: &mut usize) -> Result<(), usize> {
        use std::arch::x86_64::*;
        let k_hi = _mm256_set1_epi32(!0x7F_u32 as i32);
        let zero = _mm256_setzero_si256();
        let mut op = *o;
        let mut idx = *i;
        while idx + 16 <= n {
            let v0 = _mm256_loadu_si256(sp.add(idx) as *const __m256i);
            let v1 = _mm256_loadu_si256(sp.add(idx + 8) as *const __m256i);
            let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(v0, v1));
            let p8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p16, p16));
            _mm_storeu_si128(op as *mut __m128i, _mm256_castsi256_si128(p8));
            if _mm256_testz_si256(_mm256_or_si256(v0, v1), k_hi) != 0 {
                op = op.add(16);
                idx += 16;
            } else {
                let c0 = _mm256_cmpeq_epi32(_mm256_and_si256(v0, k_hi), zero);
                let m0 = _mm256_movemask_ps(_mm256_castsi256_ps(c0)) as u32;
                let tz = if m0 != 0xFF {
                    ((!m0) & 0xFF).trailing_zeros() as usize
                } else {
                    let c1 = _mm256_cmpeq_epi32(_mm256_and_si256(v1, k_hi), zero);
                    let m1 = _mm256_movemask_ps(_mm256_castsi256_ps(c1)) as u32;
                    8 + ((!m1) & 0xFF).trailing_zeros() as usize
                };
                let c = *sp.add(idx + tz);
                let w = write_non_ascii_u32(c, idx + tz, op.add(tz))?;
                op = op.add(tz + w);
                idx += tz + 1;
            }
        }
        *o = op;
        *i = idx;
        Ok(())
    }

    #[inline]
    unsafe fn old_ucs4_to_utf8_ptr(src: &[u32], dst: *mut u8) -> Result<usize, usize> {
        let n = src.len();
        let sp = src.as_ptr();
        let mut o = dst;
        let mut i = 0usize;
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let k_hi = vdupq_n_u32(!0x7F_u32);
            while i + 16 <= n {
                let v0 = vld1q_u32(sp.add(i));
                let v1 = vld1q_u32(sp.add(i + 4));
                let v2 = vld1q_u32(sp.add(i + 8));
                let v3 = vld1q_u32(sp.add(i + 12));
                let u01 = vcombine_u16(vmovn_u32(v0), vmovn_u32(v1));
                let u23 = vcombine_u16(vmovn_u32(v2), vmovn_u32(v3));
                vst1q_u8(o, vcombine_u8(vmovn_u16(u01), vmovn_u16(u23)));
                let or_all = vorrq_u32(vorrq_u32(v0, v1), vorrq_u32(v2, v3));
                if vmaxvq_u32(vandq_u32(or_all, k_hi)) == 0 {
                    o = o.add(16);
                    i += 16;
                } else {
                    let mut tz = 0usize;
                    while tz < 16 && *sp.add(i + tz) < 0x80 {
                        tz += 1;
                    }
                    let c = *sp.add(i + tz);
                    let w = write_non_ascii_u32(c, i + tz, o.add(tz))?;
                    o = o.add(tz + w);
                    i += tz + 1;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if n >= 16 {
                if old_has_avx512f() {
                    old_ucs4_to_utf8_avx512f(sp, n, &mut o, &mut i)?;
                } else if has_avx2_bmi1() {
                    old_ucs4_to_utf8_avx2(sp, n, &mut o, &mut i)?;
                }
            }
        }
        while i < n {
            let c = *sp.add(i);
            if c < 0x80 {
                *o = c as u8;
                o = o.add(1);
            } else {
                let w = write_non_ascii_u32(c, i, o)?;
                o = o.add(w);
            }
            i += 1;
        }
        Ok(o.offset_from(dst) as usize)
    }

    /// Throughput of each UCS-2 block kernel on real text (the UTF-8 files in
    /// TUETOKEN_CORPORA, as UCS-2, cut into ~4 KB documents like a batch).
    /// `cargo test --release --lib utf16_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn utf16_bench() {
        let files = std::env::var("TUETOKEN_CORPORA").unwrap_or_default();
        for f in files.split(',').filter(|f| !f.is_empty()) {
            let text = std::fs::read_to_string(f).unwrap();
            let all: Vec<u16> = text.chars().map(|c| if (c as u32) < 0x10000 { c as u32 as u16 } else { 0xFFFD }).collect();
            let docs: Vec<&[u16]> = all.chunks(4096).collect();
            let out_bytes: usize = docs.iter().map(|d| utf8_len(d)).sum();
            let mut line = format!("{:<28}", f.rsplit('/').next().unwrap());
            let mut best_old = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let mut sink = 0usize;
                for d in &docs {
                    let mut v = Vec::new();
                    old_ucs2_to_utf8_append(d, &mut v).unwrap();
                    sink += v.len();
                }
                assert_eq!(sink, out_bytes);
                best_old = best_old.min(t.elapsed().as_secs_f64());
            }
            line += &format!("  old: {:6.0} MB/s", out_bytes as f64 / best_old / 1e6);
            for &k in &kernels() {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t = std::time::Instant::now();
                    let mut sink = 0usize;
                    for d in &docs {
                        sink += ucs2_via(k, d).unwrap().len();
                    }
                    assert_eq!(sink, out_bytes);
                    best = best.min(t.elapsed().as_secs_f64());
                }
                line += &format!("  k{k}: {:6.0} MB/s", out_bytes as f64 / best / 1e6);
            }
            eprintln!("{line}  (UTF-8 output MB/s, best of 5)");
            // the same text as UCS-4, through the old writer and each kernel
            let all4: Vec<u32> = text.chars().map(|c| c as u32).collect();
            let docs4: Vec<&[u32]> = all4.chunks(4096).collect();
            let out4: usize = docs4.iter().map(|d| utf8_len(d)).sum();
            let mut buf = vec![0u8; 4096 * 4 + 64];
            let mut time4 = |f: &mut dyn FnMut(&[u32], *mut u8) -> usize| -> f64 {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t = std::time::Instant::now();
                    let mut sink = 0usize;
                    for d in &docs4 {
                        sink += f(d, buf.as_mut_ptr());
                    }
                    assert_eq!(sink, out4);
                    best = best.min(t.elapsed().as_secs_f64());
                }
                out4 as f64 / best / 1e6
            };
            let mut line4 = format!("{:<22}ucs4 ", f.rsplit('/').next().unwrap());
            line4 += &format!("  old: {:6.0} MB/s", time4(&mut |d, b| unsafe { old_ucs4_to_utf8_ptr(d, b).unwrap() }));
            // the old AVX2 kernel alone (old_ucs4_to_utf8_ptr picks AVX-512F where it can)
            #[cfg(target_arch = "x86_64")]
            if has_avx2_bmi1() {
                let r = time4(&mut |d, b| unsafe {
                    let (n, sp) = (d.len(), d.as_ptr());
                    let (mut o, mut i) = (b, 0usize);
                    old_ucs4_to_utf8_avx2(sp, n, &mut o, &mut i).unwrap();
                    while i < n {
                        let c = *sp.add(i);
                        if c < 0x80 {
                            *o = c as u8;
                            o = o.add(1);
                        } else {
                            o = o.add(write_non_ascii_u32(c, i, o).unwrap());
                        }
                        i += 1;
                    }
                    o.offset_from(b) as usize
                });
                line4 += &format!("  old2: {r:6.0} MB/s");
            }
            for &k in &kernels() {
                let r = time4(&mut |d, b| unsafe {
                    let (n, sp) = (d.len(), d.as_ptr());
                    let (mut o, mut i) = (b, 0usize);
                    match k {
                        #[cfg(target_arch = "x86_64")]
                        2 if n >= 19 => ucs4_to_utf8_avx2(sp, n, &mut o, &mut i),
                        #[cfg(target_arch = "x86_64")]
                        4 => ucs4_to_utf8_avx512vbmi2(sp, n, &mut o, &mut i),
                        #[cfg(target_arch = "aarch64")]
                        8 => ucs4_to_utf8_neon(sp, n, &mut o, &mut i),
                        _ => {}
                    }
                    blocks16::<u32, false>(sp, n, &mut o, &mut i, 3);
                    while i < n {
                        let c = *sp.add(i);
                        if c < 0x80 {
                            *o = c as u8;
                            o = o.add(1);
                        } else {
                            o = o.add(write_non_ascii_u32(c, i, o).unwrap());
                        }
                        i += 1;
                    }
                    o.offset_from(b) as usize
                });
                line4 += &format!("  k{k}: {r:6.0} MB/s");
            }
            eprintln!("{line4}");
        }
    }

    /// UTF-8 -> Latin-1 / UCS-2 through the VBMI2 kernel (4) or none (any
    /// other), then the scalar loop, as `utf8_to_latin1` / `utf8_to_ucs2` do,
    /// into an exact-sized buffer followed by canaries.
    fn dec_via(kernel: u8, src: &[u8], u16_out: bool) -> Vec<u32> {
        let chars = std::str::from_utf8(src).unwrap().chars().count();
        let w = if u16_out { 2 } else { 1 };
        let mut buf = vec![0xA5u8; chars * w + 64];
        let (n, p, dst) = (src.len(), src.as_ptr(), buf.as_mut_ptr());
        let (mut i, mut o) = (0usize, 0usize);
        unsafe {
            match (kernel, u16_out) {
                #[cfg(target_arch = "x86_64")]
                (4, false) if n >= 65 => utf8_to_latin1_avx512vbmi2(p, n, dst, &mut i, &mut o),
                #[cfg(target_arch = "x86_64")]
                (4, true) if n >= 34 => utf8_to_ucs2_avx512vbmi2(p, n, dst as *mut u16, &mut i, &mut o),
                _ => {}
            }
            while i < n && (*p.add(i) & 0xC0) == 0x80 {
                i += 1;
            }
            o = if u16_out { utf8_to_ucs2_scalar(p, n, dst as *mut u16, i, o) } else { utf8_to_latin1_scalar(p, n, dst, i, o) };
        }
        assert_eq!(o, chars, "kernel {kernel} count");
        assert!(buf[chars * w..].iter().all(|&b| b == 0xA5), "kernel {kernel} wrote past its output");
        (0..chars).map(|k| if u16_out { u16::from_le_bytes([buf[2 * k], buf[2 * k + 1]]) as u32 } else { buf[k] as u32 }).collect()
    }

    #[test]
    fn utf8_decoders_match_std() {
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |m: u32| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % m as u64) as u32
        };
        let ks = kernels();
        for it in 0..40_000u32 {
            let n = if it % 97 == 0 { 2000 + next(2000) as usize } else { next(300) as usize };
            let shape = next(6);
            let latin = next(2) == 0;
            let text: String = (0..n)
                .map(|_| {
                    let c = match shape {
                        0 => 0x20 + next(0x5F),
                        1 => match next(30) {
                            0 => 0xC0 + next(0x40),
                            1 => 0x2013 + next(0x10),
                            _ => 0x20 + next(0x5F),
                        },
                        2 => if next(7) == 0 { 0x20 } else { 0x400 + next(0x60) },
                        3 => if next(9) == 0 { 0x20 + next(0x5F) } else { 0x4E00 + next(0x5200) },
                        4 => if next(3) == 0 { 0x80 + next(0x80) } else { 0x20 + next(0x5F) },
                        _ => match next(3) {
                            0 => 0x20 + next(0x5F),
                            1 => 0x80 + next(0x780),
                            _ => 0xE000 + next(0x1F00),
                        },
                    };
                    let c = if latin { if c < 0x100 { c } else { 0xA0 + (c & 0x5F) } } else { c };
                    char::from_u32(c).unwrap()
                })
                .collect();
            let want: Vec<u32> = text.chars().map(|c| c as u32).collect();
            let src = text.as_bytes();
            for &k in &ks {
                if latin {
                    assert_eq!(dec_via(k, src, false), want, "latin1 kernel {k} shape {shape} n {n}");
                }
                assert_eq!(dec_via(k, src, true), want, "ucs2 kernel {k} shape {shape} n {n}");
            }
            // the public functions, exact-sized with canaries
            let chars = want.len();
            if latin {
                let mut b = vec![0xA5u8; chars + 64];
                assert_eq!(unsafe { utf8_to_latin1(src, b.as_mut_ptr()) }, chars);
                assert!(b[chars..].iter().all(|&x| x == 0xA5), "utf8_to_latin1 wrote past its output");
                assert_eq!(b[..chars].iter().map(|&x| x as u32).collect::<Vec<_>>(), want, "utf8_to_latin1 shape {shape} n {n}");
            }
            let mut b = vec![0xA5A5u16; chars + 32];
            assert_eq!(unsafe { utf8_to_ucs2(src, b.as_mut_ptr()) }, chars);
            assert!(b[chars..].iter().all(|&x| x == 0xA5A5), "utf8_to_ucs2 wrote past its output");
            assert_eq!(b[..chars].iter().map(|&x| x as u32).collect::<Vec<_>>(), want, "utf8_to_ucs2 shape {shape} n {n}");
        }
    }

    /// Deterministic sweeps over block boundaries: an ASCII prefix of every
    /// length 0..140, then a run of one character (1-, 2-, 3- and 4-byte),
    /// then an ASCII suffix. Reaches the edges random text rarely does: a
    /// lead byte exactly at the last position of a 16/32/64-byte block (a
    /// full 32- or 64-element compress), 16+ and 64+ four-byte characters in
    /// a row (a full 64-byte UCS-4 compress), and tails of 0..3 units.
    #[test]
    fn utf_edge_sweeps() {
        let chars = ['a', '\u{e9}', '\u{ff}', '\u{436}', '\u{7ff}', '\u{800}', '\u{4e2d}', '\u{e000}', '\u{ffff}', '\u{1f600}', '\u{10fffd}'];
        let ks = kernels();
        for pre in 0..140usize {
            for &ch in &chars {
                for &run in &[1usize, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130] {
                    if pre > 70 && run > 33 {
                        continue;
                    }
                    for &suf in &[0usize, 1, 2, 3, 4, 19, 40] {
                        let text: String = std::iter::repeat('x').take(pre).chain(std::iter::repeat(ch).take(run)).chain(std::iter::repeat('y').take(suf)).collect();
                        let bytes = text.as_bytes();
                        let u4: Vec<u32> = text.chars().map(|c| c as u32).collect();
                        for &k in &ks {
                            assert_eq!(ucs4_via(k, &u4), Ok(bytes.to_vec()), "ucs4 kernel {k} pre {pre} ch {ch:?} run {run} suf {suf}");
                        }
                        let mut e4 = vec![0u8; bytes.len()];
                        assert_eq!(unsafe { ucs4_to_utf8_ptr(&u4, e4.as_mut_ptr()) }, Ok(bytes.len()));
                        assert_eq!(e4, bytes);
                        if (ch as u32) < 0x10000 {
                            let u2: Vec<u16> = u4.iter().map(|&c| c as u16).collect();
                            for &k in &ks {
                                assert_eq!(ucs2_via(k, &u2), Ok(bytes.to_vec()), "ucs2 kernel {k} pre {pre} ch {ch:?} run {run} suf {suf}");
                                assert_eq!(dec_via(k, bytes, true), u4, "utf8->ucs2 kernel {k} pre {pre} ch {ch:?} run {run} suf {suf}");
                                if (ch as u32) < 0x100 {
                                    assert_eq!(dec_via(k, bytes, false), u4, "utf8->latin1 kernel {k} pre {pre} ch {ch:?} run {run} suf {suf}");
                                }
                            }
                            let mut c2 = vec![0xA5u8; bytes.len() + 8];
                            assert_eq!(unsafe { units_to_utf8(&u2, c2.as_mut_ptr()) }, Ok(bytes.len()));
                            assert_eq!(&c2[..bytes.len()], bytes);
                            assert!(c2[bytes.len()..].iter().all(|&b| b == 0xA5));
                        }
                    }
                }
            }
        }
    }

    /// The decoders before round 21 (scalar, 8-byte ASCII steps), kept as a
    /// benchmark baseline.
    unsafe fn old_utf8_to_ucs2(src: &[u8], dst: *mut u16) -> usize {
        let (n, p) = (src.len(), src.as_ptr());
        let (mut i, mut o) = (0usize, 0usize);
        while i < n {
            let b = *p.add(i);
            if b < 0x80 {
                while i + 8 <= n {
                    let w = (p.add(i) as *const u64).read_unaligned();
                    if w & 0x8080_8080_8080_8080 != 0 {
                        break;
                    }
                    for (k, &x) in w.to_le_bytes().iter().enumerate() {
                        *dst.add(o + k) = x as u16;
                    }
                    i += 8;
                    o += 8;
                }
                while i < n && *p.add(i) < 0x80 {
                    *dst.add(o) = *p.add(i) as u16;
                    i += 1;
                    o += 1;
                }
                continue;
            }
            if b < 0xE0 {
                *dst.add(o) = ((b as u16 & 0x1F) << 6) | (*p.add(i + 1) as u16 & 0x3F);
                i += 2;
            } else {
                *dst.add(o) = ((b as u16 & 0x0F) << 12) | ((*p.add(i + 1) as u16 & 0x3F) << 6) | (*p.add(i + 2) as u16 & 0x3F);
                i += 3;
            }
            o += 1;
        }
        o
    }

    unsafe fn old_utf8_to_ucs1(src: &[u8], dst: *mut u8) -> usize {
        let (n, p) = (src.len(), src.as_ptr());
        let (mut i, mut o) = (0usize, 0usize);
        while i < n {
            if i + 8 <= n {
                let w = (p.add(i) as *const u64).read_unaligned();
                if w & 0x8080_8080_8080_8080 == 0 {
                    (dst.add(o) as *mut u64).write_unaligned(w);
                    i += 8;
                    o += 8;
                    continue;
                }
            }
            let b = *p.add(i);
            if b < 0x80 {
                *dst.add(o) = b;
                i += 1;
            } else {
                *dst.add(o) = (b << 6) | (*p.add(i + 1) & 0x3F);
                i += 2;
            }
            o += 1;
        }
        o
    }

    /// Decoder throughput (UTF-8 input MB/s) per kernel vs the old scalar
    /// decoder, on ~4 KB documents of the TUETOKEN_CORPORA files: each
    /// document as UCS-2 if all its code points are < 0x10000, and as Latin-1
    /// if all are < 0x100 (so English / German give both).
    /// `cargo test --release --lib utf8_dec_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn utf8_dec_bench() {
        let files = std::env::var("TUETOKEN_CORPORA").unwrap_or_default();
        for f in files.split(',').filter(|f| !f.is_empty()) {
            let text = std::fs::read_to_string(f).unwrap();
            let mut docs: Vec<&str> = Vec::new();
            let mut a = 0usize;
            while a < text.len() {
                let mut b = (a + 4096).min(text.len());
                while !text.is_char_boundary(b) {
                    b += 1;
                }
                docs.push(&text[a..b]);
                a = b;
            }
            for (u16_out, lim) in [(true, 0x10000u32), (false, 0x100)] {
                let sel: Vec<&[u8]> = docs.iter().filter(|d| d.chars().all(|c| (c as u32) < lim)).map(|d| d.as_bytes()).collect();
                let total: usize = sel.iter().map(|d| d.len()).sum();
                if total < (1 << 20) {
                    continue;
                }
                let mut out = vec![0u16; 8192];
                let mut run = |k: i32| -> f64 {
                    let mut best = f64::MAX;
                    for _ in 0..7 {
                        let t = std::time::Instant::now();
                        let mut sink = 0usize;
                        for d in &sel {
                            let dst = out.as_mut_ptr();
                            sink += unsafe {
                                match (k, u16_out) {
                                    (-1, true) => old_utf8_to_ucs2(d, dst),
                                    (-1, false) => old_utf8_to_ucs1(d, dst as *mut u8),
                                    (_, true) => utf8_to_ucs2(d, dst),
                                    (_, false) => utf8_to_latin1(d, dst as *mut u8),
                                }
                            };
                        }
                        std::hint::black_box(sink);
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    total as f64 / best / 1e6
                };
                let (old, new) = (run(-1), run(0));
                eprintln!("{:<10} {:<7} {:5.1} MB  old {:6.0} MB/s  new {:6.0} MB/s  x{:.2}", f.rsplit('/').next().unwrap(), if u16_out { "ucs2" } else { "latin1" }, total as f64 / 1e6, old, new, new / old);
            }
        }
    }
}
