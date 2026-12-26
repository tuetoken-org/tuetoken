//! BPE merge: open-addressing hash map keyed (t1<<32|t2), with the same
//! scan-all-pairs / apply-all-lowest-rank-in-one-pass loop as the C engine.

/// One hash-map slot for rare >2M-vocab tokenizers that don't fit the packed u64 layout.
#[derive(Clone, Copy)]
struct Entry {
    key: u64, // 0 = empty slot
    rank: u32,
}

#[cfg(target_arch = "x86_64")]
#[path = "bpe_x16.rs"]
pub(crate) mod x16;

const PACK_RANK_BITS: u32 = 22;
const PACK_RANK_MASK: u32 = (1u32 << PACK_RANK_BITS) - 1;
const PACK_KEY_MASK: u64 = !(PACK_RANK_MASK as u64);
const PACK_MAX_TOK: usize = 1 << 21;
const PACK_MAX_RANK: usize = (1 << PACK_RANK_BITS) - 2; // +1 stored in 1..=PACK_RANK_MASK
/// Top 2 bits of each `targets[rank]` entry store `lr_bits(tg)` when `vocab_n <= (1 << 30)`,
/// eliminating the serialized dependent `can_lr[merged >> 2]` load after `targets[rank]`.
const TARGET_ID_MASK: u32 = 0x3FFF_FFFF;
/// When frequency-ranked dense remapping is active (`use_dense_remap`, for SentencePiece /
/// non-linear vocabs with `vocab_n <= 524,288`), each `targets[rank]` entry packs all three
/// hot fields into one 32-bit load:
/// - bits  0..19: target token ID (`0..524,287`)
/// - bits 19..30: `dense_id[tg]` (`0..1023` = top-1024 dense slot, `1024` = not in dense)
/// - bits 30..32: `lr_bits(tg)`
const TARGET_REMAP_ID_MASK: u32 = (1u32 << 19) - 1;
const DENSE_NONE: u16 = u16::MAX;
const DENSE_OVERFLOW: u16 = u16::MAX - 1;
/// Direct-indexed 2D merge-rank matrix for `(t1 | t2) < DENSE_N`:
/// `1024 × 1024 × u16 = 2 MiB` (backed by a single 2 MiB Huge Page on Linux
/// for zero dTLB misses; fits cleanly inside Apple M4's 16 MiB L2) resolves
/// ~70-80% of all post-`can_lr` BPE probes and ~85%+ of merge hits in a single
/// `movzwl` load with zero hashing, zero Bloom, and zero SIMD probing!
const DENSE_BITS: u32 = 10;
const DENSE_N: u32 = 1 << DENSE_BITS;

/// One 64-byte cache-line bucket holding 8 packed `(t1 << 43) | (t2 << 22) | (rank + 1)`
/// entries filled left-to-right in ascending rank order. Probed 8-wide in parallel
/// via AVX-512F / AVX2 / NEON with a single branch for all 8 slots and exact
/// overflow termination via `slot[7] == 0`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct MergeBucket([u64; 8]);
const _: () = assert!(std::mem::size_of::<MergeBucket>() == 64);

pub struct MergeMap {
    /// 64B cache-line SIMD-bucketed table partitioned disjointly by
    /// `(t1 | t2) < hot_t`: hot common-token merges pack into `[0..cold_off)`
    /// (~256–512 KiB, L2-resident, capturing 85–97% of hits with an L1-resident
    /// Bloom prefix), while cold long-tail merges live in `[cold_off..)`.
    /// Each partition ends with an empty sentinel bucket so probing never wraps.
    buckets: crate::chunk_table::HugeVec<MergeBucket>,
    hot_t: u32,
    hot_shift: u32,
    cold_shift: u32,
    cold_off: usize,
    /// Fallback 16-byte table (empty for all normal vocabularies < 2M tokens).
    entries: Vec<Entry>,
    mask: usize,
    shift: u32,
    /// Dense 16-bit rank table for `(d1 | d2) < DENSE_N` (2 MiB, THP-backed on Linux).
    /// `DENSE_NONE` = no merge; `DENSE_OVERFLOW` = rare rank >= 65534 (probe table).
    dense: crate::chunk_table::HugeVec<u16>,
    /// Frequency-ranked dense-slot remap for non-linear/SentencePiece vocabs whose
    /// single characters live at high IDs (e.g. Gemma-3 236,743+, Mistral 29,473+):
    /// maps the top `DENSE_N` highest-degree merge tokens to `0..DENSE_N` (`DENSE_N` = none).
    /// Empty for ByteLevel/linear vocabs (0 bytes, 0 overhead).
    dense_id: Vec<u16>,
    use_dense_remap: bool,
    /// True iff any dense-range merge had rank >= DENSE_OVERFLOW (false for gpt2/Mistral/Phi-3.5).
    has_dense_overflow: bool,
    /// Raw-byte indexed pair table `byte_pair[(b0 << 8) | b1]` (populated for
    /// ByteLevel models): packs 3 `u16` fields into one 64-bit load:
    /// - bits `0..16`: raw byte-pair merge rank (`DENSE_NONE` / `DENSE_OVERFLOW`)
    /// - bits `16..32`: exact 2D left-shield `shield_l2[b0, b1]` =
    ///   `min(rank(b0, b1), min { max(create_rank(x), rank(x, b1)) | x non-singleton, last_byte(x) == b0 })`
    /// - bits `32..48`: exact 2D right-shield `shield_r2[b0, b1]` =
    ///   `min(rank(b0, b1), min { max(create_rank(y), rank(b0, y)) | y non-singleton, first_byte(y) == b1 })`
    ///
    /// Both shields are capped at `DENSE_OVERFLOW`. Any byte pair `(b_i, b_{i+1})`
    /// satisfying `r < shield_l2[b_{i-1}, b_i] && r <= shield_r2[b_{i+1}, b_{i+2}]`
    /// is provably guaranteed to merge before either endpoint can merge outward,
    /// collapsing ~48-58% of all merge steps and ~12% of all hash probes in a
    /// single branch-free pass with ONE memory load per byte!
    byte_pair: Vec<u64>,
    has_dense_byte_overflow: bool,
    has_byte_shield: bool,
    /// Precomputed 2-bit `can_lr` flags per raw byte (256 B in L1).
    byte_lr: [u8; 256],
    /// 2-bit-per-token L1 terminal bitset (50 KiB for o200k, 12.5 KiB for gpt2):
    /// bit 0 = token ever appears as t1; bit 1 = token ever appears as t2.
    /// In real BPE vocabularies >82% of tokens never appear on the left and >85%
    /// never appear on the right, filtering most negative MergeMap probes in L1.
    can_lr: Vec<u8>,
    /// Pure-GPR k=3 Blocked Bloom filter 1-to-1 indexed with `buckets` via
    /// `bucket_of(t1, t2, h)` (hot prefix is only 32–64 KiB, fitting L1d!).
    bloom: Vec<u64>,
    /// Fast rank -> target resolution: if every merge satisfies `target == rank + off`
    /// (true for 100% of gpt2 / cl100k / o200k), `linear_off != u32::MAX` and
    /// `target(rank)` is one ADD with zero memory loads; otherwise `targets[rank]`.
    linear_off: u32,
    /// Number of token IDs covered by `can_lr` (`can_lr.len() * 4`).
    vocab_n: usize,
    /// Bitmask extracting raw target token ID from `targets[rank]`.
    target_mask: u32,
    targets: Vec<u32>,
}

impl MergeMap {
    #[cfg(test)]
    pub fn new(merges: &[(u32, u32, u32)]) -> Self {
        Self::new_with_opts(merges, false, false)
    }

    pub fn new_with_opts(merges: &[(u32, u32, u32)], allow_par: bool, allow_dense_remap: bool) -> Self {
        let mut max_tok = 255usize;
        let tg0 = merges.first().map_or(0, |&(_, _, tg)| tg);
        let mut linear_ok = !merges.is_empty();
        // Single-pass histogram of `bit_width(t1 | t2)` for table entries replaces
        // 5-6 full re-scans of `merges` when selecting `hot_t`.
        let mut hist = [0usize; 33];
        let mut n_table = 0usize;
        for (i, &(t1, t2, tg)) in merges.iter().enumerate() {
            max_tok = max_tok.max(t1 as usize).max(t2 as usize).max(tg as usize);
            if linear_ok && tg != (i as u32).wrapping_add(tg0) {
                linear_ok = false;
            }
            let or = t1 | t2;
            if or >= DENSE_N || i >= DENSE_OVERFLOW as usize {
                n_table += 1;
                let bw = 32 - or.leading_zeros();
                hist[bw as usize] += 1;
            }
        }
        let vocab_n = max_tok + 1;
        let use_packed = vocab_n <= PACK_MAX_TOK && merges.len() <= PACK_MAX_RANK;
        // For non-linear SentencePiece/byte_fallback vocabs (Gemma-2/3, Mistral,
        // Phi-3.5, Yi-1.5, ERNIE-4.5, Nemotron, SOLAR), single characters live at
        // high IDs (29k-237k), leaving the raw `< 1024` dense matrix 0-3% effective.
        // Selecting the top-1024 highest-degree merge tokens and packing `dense_id`
        // directly into bits 19..30 of `targets[rank]` gives 3-35x more L2-direct
        // dense coverage with ZERO extra loads in the hot merge loop!
        let use_dense_remap =
            allow_dense_remap && !linear_ok && use_packed && vocab_n <= (1 << 19);
        let dense_id: Vec<u16> = if use_dense_remap {
            let mut deg = vec![0u32; vocab_n];
            for (i, &(t1, t2, _)) in merges.iter().enumerate() {
                // Prioritize early (<65534) merges that fit in `dense` without overflow.
                let w = if i < DENSE_OVERFLOW as usize { 4u32 } else { 1u32 };
                unsafe {
                    *deg.get_unchecked_mut(t1 as usize) += w;
                    *deg.get_unchecked_mut(t2 as usize) += w;
                }
            }
            let mut cand: Vec<(u32, u32)> = deg
                .iter()
                .enumerate()
                .filter_map(|(t, &d)| if d > 0 { Some((d, t as u32)) } else { None })
                .collect();
            let lim = DENSE_N as usize;
            if cand.len() > lim {
                cand.select_nth_unstable_by(lim, |a, b| {
                    b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                cand.truncate(lim);
            }
            let mut map_id = vec![DENSE_N as u16; vocab_n];
            for (slot, &(_, t)) in cand.iter().enumerate() {
                map_id[t as usize] = slot as u16;
            }
            // Recompute exact `n_table` and `hist` under the remapped dense slots.
            hist = [0usize; 33];
            n_table = 0;
            for (i, &(t1, t2, _)) in merges.iter().enumerate() {
                let d1 = unsafe { *map_id.get_unchecked(t1 as usize) } as u32;
                let d2 = unsafe { *map_id.get_unchecked(t2 as usize) } as u32;
                if (d1 | d2) >= DENSE_N || i >= DENSE_OVERFLOW as usize {
                    n_table += 1;
                    let bw = 32 - (t1 | t2).leading_zeros();
                    hist[bw as usize] += 1;
                }
            }
            map_id
        } else {
            Vec::new()
        };
        if !use_packed {
            n_table = merges.len();
        }
        let mut cap = 16usize;
        while cap.saturating_mul(4) < n_table.saturating_mul(5).max(1) {
            cap <<= 1;
        }
        let bits = cap.trailing_zeros();

        let linear_off = if linear_ok { tg0 } else { u32::MAX };
        let mut targets: Vec<u32> = if linear_off == u32::MAX {
            merges.iter().map(|&(_, _, tg)| tg).collect()
        } else {
            Vec::new()
        };

        let mut can_lr = vec![0u8; ((vocab_n + 3) >> 2).next_multiple_of(4)];
        let mut dense = crate::chunk_table::HugeVec::<u16>::filled_byte(1usize << (DENSE_BITS * 2), 0xFF);
        let mut has_dense_overflow = false;
        let total_nb = (cap >> 3).max(16);
        let mask = cap - 1;
        let shift = 64 - bits;

        // Disjoint `(t1 | t2) < hot_t` cache stratification using the O(1) histogram.
        let (hot_t, hot_nb, cold_nb) = if use_packed && total_nb >= 8192 {
            let hnb = (total_nb >> 2).max(4096).min(total_nb >> 1);
            let hmax_entries = (hnb * 8 * 4) / 5; // <= 80% load factor
            let mut best_t = 0u32;
            let mut best_nhot = 0usize;
            let mut cum = 0usize;
            for &c in hist.iter().take(DENSE_BITS as usize + 1) {
                cum += c;
            }
            let mut b = (DENSE_BITS + 1) as usize;
            let mut t = DENSE_N << 1;
            while (t as usize) < vocab_n && b <= 32 {
                cum += hist[b];
                if cum <= hmax_entries {
                    best_t = t;
                    best_nhot = cum;
                    t <<= 1;
                    b += 1;
                } else {
                    break;
                }
            }
            let ncold = n_table.saturating_sub(best_nhot);
            if best_t != 0 && best_nhot != 0 && ncold != 0 {
                let mut ccap = 128usize;
                while ccap.saturating_mul(4) < ncold.saturating_mul(5).max(1) {
                    ccap <<= 1;
                }
                (best_t, hnb, (ccap >> 3).max(16))
            } else {
                (u32::MAX, total_nb, 0)
            }
        } else {
            (u32::MAX, total_nb, 0)
        };
        let hot_shift = 64 - hot_nb.trailing_zeros();
        let cold_shift = if cold_nb != 0 { 64 - cold_nb.trailing_zeros() } else { hot_shift };

        let insert_no_wrap = |vec: &mut Vec<MergeBucket>, mut b: usize, kh: u64, r: u32| {
            'ins: loop {
                if b + 1 >= vec.len() {
                    vec.push(MergeBucket([0u64; 8]));
                }
                let buck = &mut vec[b].0;
                for slot in buck.iter_mut() {
                    let e = *slot;
                    if e == 0 {
                        *slot = kh | (r as u64 + 1);
                        break 'ins;
                    }
                    if (e & PACK_KEY_MASK) == kh {
                        break 'ins;
                    }
                }
                b += 1;
            }
        };

        // Pass 1: populate L1 `can_lr` and 2 MiB `dense` (fast sequential/L2 pass).
        let mut entries = if use_packed {
            Vec::new()
        } else {
            vec![Entry { key: 0, rank: 0 }; cap]
        };
        let mut cold_off = 0usize;
        let mut buckets = crate::chunk_table::HugeVec::<MergeBucket>::empty();
        let mut bloom = Vec::new();

        if use_packed {
            // Collect overflow dense-range entries (rank >= 65534 with both tokens in dense)
            // so Pass 2 never needs to touch `dense` again and can run in parallel!
            let mut dense_ov: Vec<(u32, u32, u32)> = Vec::new();
            let did_slice = dense_id.as_slice();
            for (i, &(t1, t2, _)) in merges.iter().enumerate() {
                let r = i as u32;
                unsafe {
                    *can_lr.get_unchecked_mut((t1 as usize) >> 2) |= 1u8 << (((t1 as usize) & 3) * 2);
                    *can_lr.get_unchecked_mut((t2 as usize) >> 2) |= 2u8 << (((t2 as usize) & 3) * 2);
                }
                let (d1, d2) = if use_dense_remap {
                    unsafe {
                        (*did_slice.get_unchecked(t1 as usize) as u32, *did_slice.get_unchecked(t2 as usize) as u32)
                    }
                } else {
                    (t1, t2)
                };
                if (d1 | d2) < DENSE_N {
                    let d = unsafe { dense.get_unchecked_mut(((d1 as usize) << DENSE_BITS) | (d2 as usize)) };
                    if *d == DENSE_NONE {
                        if r < DENSE_OVERFLOW as u32 {
                            *d = r as u16;
                        } else {
                            *d = DENSE_OVERFLOW;
                            has_dense_overflow = true;
                            dense_ov.push((t1, t2, r));
                        }
                    }
                }
            }

            // 16-partition parallel in-place `HugeVec<MergeBucket>` + `bloom` builder:
            // partitions both `hot` and `cold` by top 4 hash bits (`h >> 60`) into
            // disjoint L2-resident slices built directly in-place across all cores
            // with zero intermediate `hot_vec`/`cold_vec` copy and exact first-writer-wins
            // ordering. Falls back to the 2-way serial builder for tiny vocabs or
            // pathological >32-bucket overflow chains.
            let mut par_built = false;
            if allow_par && n_table >= 32_768 && hot_nb >= 256 && (cold_nb == 0 || cold_nb >= 256) {
                use rayon::prelude::*;
                const P: usize = 16;
                const SLACK: usize = 32;
                type HashItem = (u64, u64, u32); // (kh, h, rank)
                type PartBuckets = [Vec<HashItem>; P];

                let nt = rayon::current_num_threads().clamp(2, 32);
                let chunk_sz = merges.len().div_ceil(nt);
                let est_hot = ((hot_nb * 6) / (nt * P)).max(16);
                let est_cold = if cold_nb != 0 { ((cold_nb * 6) / (nt * P)).max(16) } else { 0 };

                // Stage 1: hash & partition all table entries in parallel preserving rank order.
                let mut ov_hot: PartBuckets = std::array::from_fn(|_| Vec::new());
                let mut ov_cold: PartBuckets = std::array::from_fn(|_| Vec::new());
                for &(t1, t2, r) in &dense_ov {
                    let kh = Self::pack_key(t1, t2);
                    let h = Self::hash_packed(kh);
                    let p = (h >> 60) as usize;
                    if (t1 | t2) < hot_t {
                        ov_hot[p].push((kh, h, r));
                    } else {
                        ov_cold[p].push((kh, h, r));
                    }
                }
                let per_chunk: Vec<(PartBuckets, PartBuckets)> = merges
                    .par_chunks(chunk_sz)
                    .enumerate()
                    .map(|(ci, ch)| {
                        let base_r = (ci * chunk_sz) as u32;
                        let mut hb: [Vec<HashItem>; P] =
                            std::array::from_fn(|_| Vec::with_capacity(est_hot));
                        let mut cb: [Vec<HashItem>; P] = if cold_nb != 0 {
                            std::array::from_fn(|_| Vec::with_capacity(est_cold))
                        } else {
                            std::array::from_fn(|_| Vec::new())
                        };
                        if use_dense_remap {
                            for (off, &(t1, t2, _)) in ch.iter().enumerate() {
                                let d1 = unsafe { *did_slice.get_unchecked(t1 as usize) } as u32;
                                let d2 = unsafe { *did_slice.get_unchecked(t2 as usize) } as u32;
                                if (d1 | d2) >= DENSE_N {
                                    let kh = Self::pack_key(t1, t2);
                                    let h = Self::hash_packed(kh);
                                    let p = (h >> 60) as usize;
                                    let r = base_r + off as u32;
                                    if (t1 | t2) < hot_t {
                                        hb[p].push((kh, h, r));
                                    } else {
                                        cb[p].push((kh, h, r));
                                    }
                                }
                            }
                        } else {
                            for (off, &(t1, t2, _)) in ch.iter().enumerate() {
                                let or = t1 | t2;
                                if or >= DENSE_N {
                                    let kh = Self::pack_key(t1, t2);
                                    let h = Self::hash_packed(kh);
                                    let p = (h >> 60) as usize;
                                    let r = base_r + off as u32;
                                    if or < hot_t {
                                        hb[p].push((kh, h, r));
                                    } else {
                                        cb[p].push((kh, h, r));
                                    }
                                }
                            }
                        }
                        (hb, cb)
                    })
                    .collect();

                let c_off = if cold_nb != 0 { hot_nb + SLACK } else { 0 };
                let total_b = if cold_nb != 0 { c_off + cold_nb + SLACK } else { hot_nb + SLACK };
                let mut bv = crate::chunk_table::HugeVec::<MergeBucket>::zeroed(total_b);
                let mut bl = vec![0u64; if cold_nb != 0 { c_off + cold_nb } else { hot_nb }];

                let scatter_region = |reg_b: &mut [MergeBucket],
                                      reg_bl: &mut [u64],
                                      nb: usize,
                                      bshift: u32,
                                      ov_parts: &[Vec<HashItem>; P],
                                      is_hot: bool|
                 -> bool {
                    let part_len = nb / P;
                    let spills: Vec<Vec<(usize, u64, u32)>> = reg_b[..nb]
                        .par_chunks_mut(part_len)
                        .zip(reg_bl[..nb].par_chunks_mut(part_len))
                        .enumerate()
                        .map(|(p, (pbuck, pbloom))| {
                            let base_b = p * part_len;
                            let mut spill: Vec<(usize, u64, u32)> = Vec::new();
                            let mut insert_slice = |items: &[HashItem]| {
                                let n = items.len();
                                for j in 0..n {
                                    if j + 16 < n {
                                        let ph = unsafe { items.get_unchecked(j + 16).1 };
                                        let plb = ((ph >> bshift) as usize) - base_b;
                                        unsafe {
                                            crate::chunk_table::prefetch(pbloom.as_ptr().add(plb) as *const u8);
                                            crate::chunk_table::prefetch(pbuck.as_ptr().add(plb) as *const u8);
                                        }
                                    }
                                    let (kh, h, r) = unsafe { *items.get_unchecked(j) };
                                    let mut lb = ((h >> bshift) as usize) - base_b;
                                    unsafe {
                                        *pbloom.get_unchecked_mut(lb) |= Self::bloom_mask(h);
                                    }
                                    let mut placed = false;
                                    while lb < part_len {
                                        let buck = &mut unsafe { pbuck.get_unchecked_mut(lb) }.0;
                                        for slot in buck.iter_mut() {
                                            let e = *slot;
                                            if e == 0 {
                                                *slot = kh | (r as u64 + 1);
                                                placed = true;
                                                break;
                                            }
                                            if (e & PACK_KEY_MASK) == kh {
                                                placed = true;
                                                break;
                                            }
                                        }
                                        if placed {
                                            break;
                                        }
                                        lb += 1;
                                    }
                                    if !placed {
                                        spill.push((base_b + part_len, kh, r));
                                    }
                                }
                            };
                            insert_slice(&ov_parts[p]);
                            for ch in &per_chunk {
                                let slice = if is_hot { &ch.0[p] } else { &ch.1[p] };
                                insert_slice(slice);
                            }
                            spill
                        })
                        .collect();

                    let lim = reg_b.len();
                    for sp in spills {
                        for (mut b, kh, r) in sp {
                            'ins: loop {
                                if b + 1 >= lim {
                                    return false;
                                }
                                let buck = &mut reg_b[b].0;
                                for slot in buck.iter_mut() {
                                    let e = *slot;
                                    if e == 0 {
                                        *slot = kh | (r as u64 + 1);
                                        break 'ins;
                                    }
                                    if (e & PACK_KEY_MASK) == kh {
                                        break 'ins;
                                    }
                                }
                                b += 1;
                            }
                        }
                    }
                    true
                };

                let ok = if cold_nb != 0 {
                    let (b_hot, b_cold) = bv.split_at_mut(c_off);
                    let (bl_hot, bl_cold) = bl.split_at_mut(c_off);
                    let (ok_h, ok_c) = rayon::join(
                        || scatter_region(b_hot, bl_hot, hot_nb, hot_shift, &ov_hot, true),
                        || scatter_region(b_cold, bl_cold, cold_nb, cold_shift, &ov_cold, false),
                    );
                    ok_h && ok_c
                } else {
                    scatter_region(&mut bv, &mut bl, hot_nb, hot_shift, &ov_hot, true)
                };
                if ok {
                    cold_off = c_off;
                    buckets = bv;
                    bloom = bl;
                    par_built = true;
                }
            }

            if !par_built {
                let build_part = |want_hot: bool, nb: usize, bshift: u32| -> (Vec<MergeBucket>, Vec<u64>) {
                    let mut vec = vec![MergeBucket([0u64; 8]); nb + 1];
                    let mut bl = vec![0u64; nb];
                    const RING: usize = 32;
                    let mut ring = [(0usize, 0u64, 0u64, 0u32); RING];
                    let mut rlen = 0usize;
                    let flush_one = |vec: &mut Vec<MergeBucket>, bl: &mut Vec<u64>, (b, kh, h, r): (usize, u64, u64, u32)| {
                        bl[b] |= Self::bloom_mask(h);
                        insert_no_wrap(vec, b, kh, r);
                    };
                    let mut push_item = |vec: &mut Vec<MergeBucket>, bl: &mut Vec<u64>, t1: u32, t2: u32, r: u32| {
                        let kh = Self::pack_key(t1, t2);
                        let h = Self::hash_packed(kh);
                        let b = (h >> bshift) as usize;
                        unsafe {
                            crate::chunk_table::prefetch(bl.as_ptr().add(b) as *const u8);
                            crate::chunk_table::prefetch(vec.as_ptr().add(b) as *const u8);
                        }
                        let slot = rlen & (RING - 1);
                        if rlen >= RING {
                            flush_one(vec, bl, ring[slot]);
                        }
                        ring[slot] = (b, kh, h, r);
                        rlen += 1;
                    };
                    if want_hot {
                        for &(t1, t2, r) in &dense_ov {
                            if (t1 | t2) < hot_t {
                                push_item(&mut vec, &mut bl, t1, t2, r);
                            }
                        }
                        if use_dense_remap {
                            for (i, &(t1, t2, _)) in merges.iter().enumerate() {
                                if (t1 | t2) < hot_t {
                                    let d1 = unsafe { *did_slice.get_unchecked(t1 as usize) } as u32;
                                    let d2 = unsafe { *did_slice.get_unchecked(t2 as usize) } as u32;
                                    if (d1 | d2) >= DENSE_N {
                                        push_item(&mut vec, &mut bl, t1, t2, i as u32);
                                    }
                                }
                            }
                        } else {
                            for (i, &(t1, t2, _)) in merges.iter().enumerate() {
                                let or = t1 | t2;
                                if or >= DENSE_N && or < hot_t {
                                    push_item(&mut vec, &mut bl, t1, t2, i as u32);
                                }
                            }
                        }
                    } else {
                        for &(t1, t2, r) in &dense_ov {
                            if (t1 | t2) >= hot_t {
                                push_item(&mut vec, &mut bl, t1, t2, r);
                            }
                        }
                        if use_dense_remap {
                            for (i, &(t1, t2, _)) in merges.iter().enumerate() {
                                if (t1 | t2) >= hot_t {
                                    let d1 = unsafe { *did_slice.get_unchecked(t1 as usize) } as u32;
                                    let d2 = unsafe { *did_slice.get_unchecked(t2 as usize) } as u32;
                                    if (d1 | d2) >= DENSE_N {
                                        push_item(&mut vec, &mut bl, t1, t2, i as u32);
                                    }
                                }
                            }
                        } else {
                            for (i, &(t1, t2, _)) in merges.iter().enumerate() {
                                let or = t1 | t2;
                                if or >= DENSE_N && or >= hot_t {
                                    push_item(&mut vec, &mut bl, t1, t2, i as u32);
                                }
                            }
                        }
                    }
                    let start = rlen.saturating_sub(RING);
                    for k in start..rlen {
                        flush_one(&mut vec, &mut bl, ring[k & (RING - 1)]);
                    }
                    (vec, bl)
                };

                let (hot_vec, hot_bloom, cold_vec, cold_bloom) = if cold_nb != 0 {
                    if allow_par {
                        let ((hv, hb), (cv, cb)) = rayon::join(
                            || build_part(true, hot_nb, hot_shift),
                            || build_part(false, cold_nb, cold_shift),
                        );
                        (hv, hb, cv, cb)
                    } else {
                        let (hv, hb) = build_part(true, hot_nb, hot_shift);
                        let (cv, cb) = build_part(false, cold_nb, cold_shift);
                        (hv, hb, cv, cb)
                    }
                } else {
                    let (hv, hb) = build_part(true, hot_nb, hot_shift);
                    (hv, hb, Vec::new(), Vec::new())
                };
                cold_off = if cold_nb != 0 { hot_vec.len() } else { 0 };
                let mut bv = crate::chunk_table::HugeVec::<MergeBucket>::zeroed(hot_vec.len() + cold_vec.len());
                bv[..hot_vec.len()].copy_from_slice(&hot_vec);
                if !cold_vec.is_empty() {
                    bv[cold_off..].copy_from_slice(&cold_vec);
                }
                buckets = bv;
                bloom = if cold_nb != 0 {
                    let mut bl = vec![0u64; cold_off + cold_nb];
                    bl[..hot_nb].copy_from_slice(&hot_bloom);
                    bl[cold_off..cold_off + cold_nb].copy_from_slice(&cold_bloom);
                    bl
                } else {
                    hot_bloom
                };
            }
        } else {
            let mut hot_bloom = vec![0u64; total_nb];
            for (i, &(t1, t2, _tg)) in merges.iter().enumerate() {
                let r = i as u32;
                can_lr[(t1 as usize) >> 2] |= 1u8 << (((t1 as usize) & 3) * 2);
                can_lr[(t2 as usize) >> 2] |= 2u8 << (((t2 as usize) & 3) * 2);
                if (t1 | t2) < DENSE_N {
                    let d = &mut dense[((t1 as usize) << DENSE_BITS) | (t2 as usize)];
                    if *d == DENSE_NONE {
                        if r < DENSE_OVERFLOW as u32 {
                            *d = r as u16;
                        } else {
                            *d = DENSE_OVERFLOW;
                            has_dense_overflow = true;
                        }
                    }
                }
                let key = Self::key(t1, t2);
                let h = Self::hash_key(key);
                hot_bloom[(h >> hot_shift) as usize] |= Self::bloom_mask(h);
                let mut idx = (h >> shift) as usize;
                while entries[idx].key != 0 {
                    if entries[idx].key == key {
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
                if entries[idx].key == 0 {
                    entries[idx] = Entry { key, rank: r };
                }
            }
            bloom = hot_bloom;
        }
        let target_mask = if use_dense_remap {
            for slot in &mut targets {
                let tg = *slot;
                let b = (tg as usize) >> 2;
                let lr = if b < can_lr.len() {
                    (unsafe { *can_lr.get_unchecked(b) } >> (((tg as usize) & 3) * 2)) & 3
                } else {
                    0
                };
                let did = unsafe { *dense_id.get_unchecked(tg as usize) } as u32;
                *slot = tg | (did << 19) | ((lr as u32) << 30);
            }
            TARGET_REMAP_ID_MASK
        } else if !targets.is_empty() && vocab_n <= (1 << 30) {
            // Pack `lr_bits(tg)` into unused bits 30..32 of `targets[rank]` so
            // non-linear vocabs get `(merged, mlr)` in ONE load.
            for slot in &mut targets {
                let tg = *slot;
                let b = (tg as usize) >> 2;
                let lr = if b < can_lr.len() {
                    (unsafe { *can_lr.get_unchecked(b) } >> (((tg as usize) & 3) * 2)) & 3
                } else {
                    0
                };
                *slot = tg | ((lr as u32) << 30);
            }
            TARGET_ID_MASK
        } else {
            u32::MAX
        };
        MergeMap {
            buckets,
            hot_t,
            hot_shift,
            cold_shift,
            cold_off,
            entries,
            mask,
            shift,
            dense,
            dense_id,
            use_dense_remap,
            has_dense_overflow,
            byte_pair: Vec::new(),
            has_dense_byte_overflow: false,
            has_byte_shield: false,
            byte_lr: [0u8; 256],
            can_lr,
            bloom,
            linear_off,
            vocab_n,
            target_mask,
            targets,
        }
    }

    /// Precompute direct raw-byte pair ranks and exact 2D-shield bounds packed
    /// into `byte_pair[(b0 << 8) | b1]` for ByteLevel models so cold BPE reads
    /// straight from `&[u8]` and collapses provably rank-dominated byte pairs
    /// with a single 64-bit load per byte before entering the merge loop.
    pub fn init_byte_tables(
        &mut self,
        singleton: &[i32; 256],
        merges: &[(u32, u32, u32)],
        monotonic: bool,
    ) -> bool {
        if self.buckets.is_empty()
            || self.use_dense_remap
            || singleton.iter().any(|&t| t < 0 || (t as usize) >= self.vocab_n)
        {
            return false;
        }
        let mut rank_tbl = vec![DENSE_NONE; 1 << 16];
        let mut sl_tbl = vec![DENSE_OVERFLOW; 1 << 16];
        let mut sr_tbl = vec![DENSE_OVERFLOW; 1 << 16];
        let mut ov = false;
        for (b0, &st0) in singleton.iter().enumerate() {
            let t0 = st0 as u32;
            self.byte_lr[b0] = self.lr_bits(t0);
            for (b1, &st1) in singleton.iter().enumerate() {
                let t1 = st1 as u32;
                let r = self.lookup_rank(t0, t1);
                if r != u32::MAX {
                    let idx = (b0 << 8) | b1;
                    if r < DENSE_OVERFLOW as u32 {
                        let r16 = r as u16;
                        rank_tbl[idx] = r16;
                        sl_tbl[idx] = r16;
                        sr_tbl[idx] = r16;
                    } else {
                        rank_tbl[idx] = DENSE_OVERFLOW;
                        ov = true;
                    }
                }
            }
        }
        self.has_dense_byte_overflow = ov;
        self.has_byte_shield = false;

        if monotonic {
            // Require 256 distinct singleton IDs so every token has a unique
            // exact `first_byte` and `last_byte` (true for all real ByteLevel models).
            // Pack `(create_rank: u32, first_b: u8, last_b: u8, flags: u8)` into one `u64`
            // per token (1 cache line instead of 4 scattered arrays) and fuse the two
            // passes over `merges` into ONE single monotonic pass!
            // Layout:
            //   bits  0..32: create_rank (u32::MAX if not created by a merge)
            //   bits 32..40: first_b
            //   bits 40..48: last_b
            //   bit  48:     has_bounds (first_b/last_b valid)
            //   bit  49:     is_singleton
            const FLAG_BOUNDS: u64 = 1u64 << 48;
            const FLAG_SING: u64 = 1u64 << 49;
            const INIT_META: u64 = u32::MAX as u64;
            let mut meta = vec![INIT_META; self.vocab_n];
            let mut distinct = true;
            for (b, &t) in singleton.iter().enumerate() {
                let tu = t as usize;
                if (meta[tu] & FLAG_SING) != 0 {
                    distinct = false;
                    break;
                }
                let bv = b as u64;
                meta[tu] = INIT_META | (bv << 32) | (bv << 40) | FLAG_BOUNDS | FLAG_SING;
            }
            if distinct {
                let mut ok = true;
                let vn = self.vocab_n;
                for (i, &(t1, t2, tg)) in merges.iter().enumerate() {
                    let u1 = t1 as usize;
                    let u2 = t2 as usize;
                    let tu = tg as usize;
                    if tu >= vn {
                        ok = false;
                        break;
                    }
                    let mtg = unsafe { *meta.get_unchecked(tu) };
                    if (mtg & FLAG_SING) != 0 {
                        ok = false;
                        break;
                    }
                    let r = i as u32;
                    let mut new_mtg = if (mtg as u32) == u32::MAX {
                        (mtg & !0xFFFF_FFFFu64) | (r as u64)
                    } else {
                        mtg
                    };
                    if u1 < vn && u2 < vn {
                        let m1 = unsafe { *meta.get_unchecked(u1) };
                        let m2 = unsafe { *meta.get_unchecked(u2) };
                        if (m1 & FLAG_BOUNDS) != 0 && (m2 & FLAG_BOUNDS) != 0 {
                            let fb1 = (m1 >> 32) & 0xFF;
                            let lb2 = (m2 >> 40) & 0xFF;
                            if (new_mtg & FLAG_BOUNDS) == 0 {
                                new_mtg |= (fb1 << 32) | (lb2 << 40) | FLAG_BOUNDS;
                            } else if ((new_mtg >> 32) & 0xFF) != fb1 || ((new_mtg >> 40) & 0xFF) != lb2 {
                                ok = false;
                                break;
                            }
                            let s1 = (m1 & FLAG_SING) != 0;
                            let s2 = (m2 & FLAG_SING) != 0;
                            // Because `monotonic == true`, `m1` and `m2` are finalized before `i`.
                            if !s1 && s2 {
                                let cr1 = m1 as u32;
                                if cr1 != u32::MAX {
                                    let lb1 = ((m1 >> 40) & 0xFF) as usize;
                                    let b2 = ((m2 >> 32) & 0xFF) as usize;
                                    let idx = (lb1 << 8) | b2;
                                    let v = cr1.max(r).min(DENSE_OVERFLOW as u32) as u16;
                                    let slot = unsafe { sl_tbl.get_unchecked_mut(idx) };
                                    if v < *slot {
                                        *slot = v;
                                    }
                                }
                            } else if s1 && !s2 {
                                let cr2 = m2 as u32;
                                if cr2 != u32::MAX {
                                    let b1 = ((m1 >> 32) & 0xFF) as usize;
                                    let fb2 = ((m2 >> 32) & 0xFF) as usize;
                                    let idx = (b1 << 8) | fb2;
                                    let v = cr2.max(r).min(DENSE_OVERFLOW as u32) as u16;
                                    let slot = unsafe { sr_tbl.get_unchecked_mut(idx) };
                                    if v < *slot {
                                        *slot = v;
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        *meta.get_unchecked_mut(tu) = new_mtg;
                    }
                }
                if ok {
                    self.has_byte_shield = true;
                } else {
                    for i in 0..(1 << 16) {
                        let r = rank_tbl[i];
                        let v = if r < DENSE_OVERFLOW { r } else { DENSE_OVERFLOW };
                        sl_tbl[i] = v;
                        sr_tbl[i] = v;
                    }
                }
            }
        }
        if !self.has_byte_shield {
            self.has_byte_shield = self.plain_shields(singleton, merges, &mut sl_tbl, &mut sr_tbl);
        }
        let mut bp = vec![0u64; 1 << 16];
        for i in 0..(1 << 16) {
            let r = rank_tbl[i];
            let pair_lr = if r < DENSE_OVERFLOW {
                self.lr_bits(self.target(r as u32)) as u64
            } else {
                0u64
            };
            let b0_lr = self.byte_lr[i >> 8] as u64;
            bp[i] = (r as u64)
                | ((sl_tbl[i] as u64) << 16)
                | ((sr_tbl[i] as u64) << 32)
                | (pair_lr << 48)
                | (b0_lr << 50);
        }
        self.byte_pair = bp;
        true
    }

    /// The shields of [`Self::byte_pair`] for merges in any order (without
    /// `create_rank`): the lowest rank of a merge `(x, b1)` with
    /// `last_byte(x) == b0` (left), or `(b0, y)` with `first_byte(y) == b1`
    /// (right). `false` if the bytes of a token are not well defined.
    ///
    /// A pair of bytes with a rank `r` below both shields is merged before
    /// anything else can take one of the two, so it may be merged first, if
    /// the token `t` it makes then waits for its turn: no merge of `t` with a
    /// neighbour may have a rank below `r`. Vocabularies whose merges are in
    /// creation order have none. Where there is one, the shield for that
    /// neighbour is lowered until it stops the pair.
    fn plain_shields(&self, singleton: &[i32; 256], merges: &[(u32, u32, u32)], sl: &mut [u16], sr: &mut [u16]) -> bool {
        const NONE: u32 = u32::MAX;
        const SINGLE: u32 = 1 << 16;
        // first byte << 8 | last byte of every token that merges can make
        let mut edge = vec![NONE; self.vocab_n];
        for (b, &t) in singleton.iter().enumerate() {
            let e = &mut edge[t as usize];
            if *e != NONE {
                return false;
            }
            *e = SINGLE | (b as u32) << 8 | b as u32;
        }
        let of = |v: &[u32], t: u32| v.get(t as usize).copied().unwrap_or(NONE);
        // A token may be used by a merge before the merge that makes it.
        let (mut new, mut skipped) = (true, true);
        while new && skipped {
            (new, skipped) = (false, false);
            for &(a, b, t) in merges {
                let (ea, eb, et) = (of(&edge, a), of(&edge, b), of(&edge, t));
                if ea == NONE || eb == NONE {
                    skipped = true;
                    continue;
                }
                let e = (ea & 0xFF00) | (eb & 0xFF);
                if et == NONE && (t as usize) < edge.len() {
                    edge[t as usize] = e;
                    new = true;
                } else if et != e {
                    return false;
                }
            }
        }
        sl.fill(DENSE_OVERFLOW);
        sr.fill(DENSE_OVERFLOW);
        // rank of the pair of bytes that makes a token
        let mut pair = vec![NONE; self.vocab_n];
        // higher ranks are no limit, and not in the first pass
        let low = || merges.iter().enumerate().take(DENSE_OVERFLOW as usize);
        for (r, &(a, b, t)) in low() {
            let (ea, eb) = (of(&edge, a), of(&edge, b));
            if ea == NONE || eb == NONE {
                continue;
            }
            let at = ((ea & 0xFF) << 8 | eb >> 8 & 0xFF) as usize;
            if eb & SINGLE != 0 {
                sl[at] = sl[at].min(r as u16);
            }
            if ea & SINGLE != 0 {
                sr[at] = sr[at].min(r as u16);
            }
            if ea & eb & SINGLE != 0 {
                pair[t as usize] = r as u32;
            }
        }
        for (r, &(a, b, _)) in low() {
            let (ea, eb) = (of(&edge, a), of(&edge, b));
            if ea == NONE || eb == NONE {
                continue;
            }
            let at = ((ea & 0xFF) << 8 | eb >> 8 & 0xFF) as usize;
            let (pa, pb) = (of(&pair, a), of(&pair, b));
            // `b` (or `a`) is made of two bytes, but only after this merge
            if pb != NONE && pb > r as u32 {
                sl[at] = sl[at].min(pb as u16);
            }
            if pa != NONE && pa > r as u32 {
                sr[at] = sr[at].min(pa as u16 - 1);
            }
        }
        true
    }

    #[inline(always)]
    fn pack_key(t1: u32, t2: u32) -> u64 {
        ((t1 as u64) << 43) | ((t2 as u64) << PACK_RANK_BITS)
    }

    /// Full 64-bit hash directly from packed `kh` (zero `key(t1, t2)` branch!).
    #[inline(always)]
    fn hash_packed(kh: u64) -> u64 {
        (kh ^ (kh >> 21)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    /// Pure-GPR k=3 Blocked Bloom mask from high-entropy avalanche bits 26..43
    /// (disjoint from `b = h >> bshift`). Rejects ~99.1% of negative probes in
    /// one L2 load while keeping 3 scalar shifts out of LLVM's 4-lane AVX2 SLP
    /// vectorizer (zero GPR<->XMM crossings, zero Bloom load sinking).
    #[inline(always)]
    fn bloom_mask(h: u64) -> u64 {
        let m0 = 1u64.wrapping_shl((h >> 26) as u32);
        let m1 = 1u64.wrapping_shl((h >> 32) as u32);
        let m2 = 1u64.wrapping_shl((h >> 38) as u32);
        m0 | m1 | m2
    }

    /// (0,0) packs to 0 (the empty sentinel); remap it to u64::MAX so it does
    /// not alias the common pair (0,1) — the same fix as the C version.
    #[inline(always)]
    fn key(t1: u32, t2: u32) -> u64 {
        let k = ((t1 as u64) << 32) | (t2 as u64);
        if k == 0 { u64::MAX } else { k }
    }

    /// Full 64-bit hash for an unpacked pair key (fallback >2M vocab).
    #[inline(always)]
    fn hash_key(key: u64) -> u64 {
        (key ^ (key >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    /// Branchless home-bucket address in the disjoint hot/cold layout.
    #[inline(always)]
    fn bucket_of(&self, t1: u32, t2: u32, h: u64) -> usize {
        if (t1 | t2) < self.hot_t {
            (h >> self.hot_shift) as usize
        } else {
            self.cold_off + ((h >> self.cold_shift) as usize)
        }
    }

    /// Decode an already-loaded `dense` u16 entry (lets callers issue two or
    /// more `dense` / `bloom` loads back-to-back for MLP before branching).
    #[inline(always)]
    unsafe fn decode_dense(&self, d: u16, t1: u32, t2: u32) -> u32 {
        if d < DENSE_OVERFLOW {
            d as u32
        } else if d == DENSE_NONE {
            u32::MAX
        } else {
            self.probe_dense_overflow(t1, t2)
        }
    }

    /// Map a token ID to its dense-matrix slot (`0..DENSE_N` = in dense,
    /// `DENSE_N` = not in dense). For ByteLevel/linear vocabs (`!use_dense_remap`),
    /// slot is the identity `t` (`< DENSE_N`).
    #[inline(always)]
    fn dense_slot(&self, t: u32) -> u32 {
        if self.use_dense_remap {
            self.dense_id.get(t as usize).copied().unwrap_or(DENSE_N as u16) as u32
        } else {
            t
        }
    }

    /// Direct-indexed O(1) lookup in the `DENSE_N × DENSE_N` L2 merge matrix
    /// using pre-resolved dense slots `(d1, d2) < DENSE_N` and original IDs `(t1, t2)`
    /// for rare `DENSE_OVERFLOW` fallback.
    ///
    /// SAFETY: caller guarantees `d1 < DENSE_N && d2 < DENSE_N`.
    #[inline(always)]
    unsafe fn lookup_dense_at(&self, d1: u32, d2: u32, t1: u32, t2: u32) -> u32 {
        let d = *self.dense.get_unchecked(((d1 as usize) << DENSE_BITS) | (d2 as usize));
        self.decode_dense(d, t1, t2)
    }

    /// Direct-indexed O(1) lookup in the `DENSE_N × DENSE_N` L2 merge matrix
    /// for `(t1 | t2) < DENSE_N` (identity dense slots, `!use_dense_remap`).
    ///
    /// SAFETY: caller guarantees `!self.use_dense_remap && t1 < DENSE_N && t2 < DENSE_N`.
    #[inline(always)]
    unsafe fn lookup_dense(&self, t1: u32, t2: u32) -> u32 {
        let d = *self.dense.get_unchecked(((t1 as usize) << DENSE_BITS) | (t2 as usize));
        self.decode_dense(d, t1, t2)
    }

    /// Pure-GPR k=3 Bloom hit test via right-shifts (40% fewer ops than `1 << s`
    /// and prevents LLVM SLP-vectorization into XMM on dual left+right probes).
    #[inline(always)]
    fn bloom_hit(w: u64, h: u64) -> bool {
        let b0 = w.wrapping_shr((h >> 26) as u32);
        let b1 = w.wrapping_shr((h >> 32) as u32);
        let b2 = w.wrapping_shr((h >> 38) as u32);
        ((b0 & b1 & b2) & 1) != 0
    }

    #[inline(always)]
    fn bloom_may_contain_b(&self, h: u64, b: usize) -> bool {
        let w = unsafe { *self.bloom.get_unchecked(b) };
        Self::bloom_hit(w, h)
    }

    #[inline(always)]
    fn bloom_may_contain(&self, h: u64) -> bool {
        self.bloom_may_contain_b(h, (h >> self.hot_shift) as usize)
    }

    #[inline(always)]
    fn lr_bits(&self, t: u32) -> u8 {
        let b = (t as usize) >> 2;
        if b >= self.can_lr.len() {
            return 0;
        }
        // SAFETY: bounds checked just above.
        (unsafe { *self.can_lr.get_unchecked(b) } >> (((t as usize) & 3) * 2)) & 3
    }

    /// Bounds-check-free `lr_bits` for tokens guaranteed `< self.vocab_n`
    /// (all merge targets and validated ByteLevel singletons).
    #[inline(always)]
    unsafe fn lr_bits_unchecked(&self, t: u32) -> u8 {
        let b = (t as usize) >> 2;
        (*self.can_lr.get_unchecked(b) >> (((t as usize) & 3) * 2)) & 3
    }

    #[inline(always)]
    fn can_merge(&self, t1: u32, t2: u32) -> bool {
        let b1 = (t1 as usize) >> 2;
        let b2 = (t2 as usize) >> 2;
        if b1 >= self.can_lr.len() || b2 >= self.can_lr.len() {
            return false;
        }
        // SAFETY: bounds checked just above.
        let f1 = unsafe { *self.can_lr.get_unchecked(b1) } >> (((t1 as usize) & 3) * 2);
        let f2 = unsafe { *self.can_lr.get_unchecked(b2) } >> (((t2 as usize) & 3) * 2);
        (f1 & 1) & (f2 >> 1) != 0
    }

    /// Resolve a valid merge `rank` to its target token ID (no hash lookup).
    #[inline(always)]
    pub fn target(&self, rank: u32) -> u32 {
        if self.linear_off != u32::MAX {
            rank.wrapping_add(self.linear_off)
        } else {
            // SAFETY: rank came from a valid entry in this MergeMap.
            (unsafe { *self.targets.get_unchecked(rank as usize) }) & self.target_mask
        }
    }

    /// Resolve a valid merge `rank` to `(target_id, dense_slot, lr_bits)` in a
    /// single load when `use_dense_remap` is true (SentencePiece / non-linear vocabs).
    ///
    /// SAFETY: caller guarantees `rank` is valid and `!self.buckets.is_empty()`.
    #[inline(always)]
    unsafe fn target_did_lr_unchecked(&self, rank: u32) -> (u32, u32, u8) {
        if self.use_dense_remap {
            let raw = *self.targets.get_unchecked(rank as usize);
            (raw & TARGET_REMAP_ID_MASK, (raw >> 19) & 0x7FF, (raw >> 30) as u8)
        } else if self.linear_off != u32::MAX {
            let m = rank.wrapping_add(self.linear_off);
            (m, m.min(DENSE_N), self.lr_bits_unchecked(m))
        } else {
            let raw = *self.targets.get_unchecked(rank as usize);
            let m = raw & TARGET_ID_MASK;
            (m, m.min(DENSE_N), (raw >> 30) as u8)
        }
    }

    /// Portable scalar 64B-bucket probe (zero-wrap via partition sentinel).
    #[cfg(not(target_arch = "aarch64"))]
    #[inline(always)]
    fn probe_bucket_scalar(&self, kh: u64, b: usize) -> u32 {
        let mut bp = unsafe { self.buckets.as_ptr().add(b) };
        loop {
            let buck = unsafe { &(*bp).0 };
            for &e in buck {
                let diff = e ^ kh;
                if diff.wrapping_sub(1) < (1u64 << PACK_RANK_BITS) - 1 {
                    return (diff as u32) - 1;
                }
                if e == 0 {
                    return u32::MAX;
                }
            }
            bp = unsafe { bp.add(1) };
        }
    }

    /// ARM64 NEON 8-wide branchless 64B-bucket probe: loads one cache line
    /// (`2 x ldp q`), compares all 8 keys in parallel, and OR-reduces the
    /// matching slot's value directly in registers (zero wrap, zero `tzcnt`,
    /// single branch for all 8 slots).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn probe_bucket_neon(&self, kh: u64, b: usize) -> u32 {
        use std::arch::aarch64::*;
        let mut bp = self.buckets.as_ptr().add(b);
        let km = vdupq_n_u64(PACK_KEY_MASK);
        let tgt = vdupq_n_u64(kh);
        loop {
            let p = (*bp).0.as_ptr();
            let v0 = vld1q_u64(p);
            let v1 = vld1q_u64(p.add(2));
            let v2 = vld1q_u64(p.add(4));
            let v3 = vld1q_u64(p.add(6));
            let c0 = vceqq_u64(vandq_u64(v0, km), tgt);
            let c1 = vceqq_u64(vandq_u64(v1, km), tgt);
            let c2 = vceqq_u64(vandq_u64(v2, km), tgt);
            let c3 = vceqq_u64(vandq_u64(v3, km), tgt);
            let h01 = vorrq_u64(vandq_u64(c0, v0), vandq_u64(c1, v1));
            let h23 = vorrq_u64(vandq_u64(c2, v2), vandq_u64(c3, v3));
            let hit = vorrq_u64(h01, h23);
            let val = vgetq_lane_u64::<0>(hit) | vgetq_lane_u64::<1>(hit);
            if val != 0 {
                return ((val as u32) & PACK_RANK_MASK) - 1;
            }
            if (*bp).0[7] == 0 {
                return u32::MAX;
            }
            bp = bp.add(1);
        }
    }

    /// x86_64 AVX-512F 8-wide branchless 64B-bucket probe: 1 aligned 64B load,
    /// `vpandq`, `vpcmpeqq`, and `vpcompressq` extract the matching rank in
    /// registers with 1 branch across all 8 slots and zero wrap masking.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,bmi1,bmi2")]
    #[inline]
    unsafe fn probe_bucket_avx512(&self, kh: u64, b: usize) -> u32 {
        use std::arch::x86_64::*;
        let mut bp = self.buckets.as_ptr().add(b);
        let km = _mm512_set1_epi64(PACK_KEY_MASK as i64);
        let tgt = _mm512_set1_epi64(kh as i64);
        loop {
            let v = _mm512_load_si512(bp as *const _);
            let m = _mm512_cmpeq_epi64_mask(_mm512_and_si512(v, km), tgt);
            if m != 0 {
                let hit = _mm512_maskz_compress_epi64(m, v);
                let lo = _mm512_cvtsi512_si32(hit) as u32;
                return (lo & PACK_RANK_MASK) - 1;
            }
            if (*bp).0[7] == 0 {
                return u32::MAX;
            }
            bp = bp.add(1);
        }
    }

    /// x86_64 AVX2 8-wide branchless 64B-bucket probe: 2 aligned 32B loads +
    /// register OR-reduce with 1 branch across all 8 slots and zero wrap masking.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    #[inline]
    unsafe fn probe_bucket_avx2(&self, kh: u64, b: usize) -> u32 {
        use std::arch::x86_64::*;
        let mut bp = self.buckets.as_ptr().add(b);
        let km = _mm256_set1_epi64x(PACK_KEY_MASK as i64);
        let tgt = _mm256_set1_epi64x(kh as i64);
        loop {
            let p = bp as *const __m256i;
            let v0 = _mm256_load_si256(p);
            let v1 = _mm256_load_si256(p.add(1));
            let c0 = _mm256_cmpeq_epi64(_mm256_and_si256(v0, km), tgt);
            let c1 = _mm256_cmpeq_epi64(_mm256_and_si256(v1, km), tgt);
            let hit = _mm256_or_si256(_mm256_and_si256(c0, v0), _mm256_and_si256(c1, v1));
            let lo128 = _mm256_castsi256_si128(hit);
            let hi128 = _mm256_extracti128_si256::<1>(hit);
            let r128 = _mm_or_si128(lo128, hi128);
            let val = (_mm_cvtsi128_si64(r128) | _mm_extract_epi64::<1>(r128)) as u64;
            if val != 0 {
                return ((val as u32) & PACK_RANK_MASK) - 1;
            }
            if (*bp).0[7] == 0 {
                return u32::MAX;
            }
            bp = bp.add(1);
        }
    }

    #[inline(always)]
    fn probe_bucket_best(&self, kh: u64, b: usize) -> u32 {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { self.probe_bucket_neon(kh, b) }
        }
        #[cfg(target_arch = "x86_64")]
        {
            match bpe_x86_tier() {
                3 => unsafe { self.probe_bucket_avx512(kh, b) },
                2 => unsafe { self.probe_bucket_avx2(kh, b) },
                _ => self.probe_bucket_scalar(kh, b),
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            self.probe_bucket_scalar(kh, b)
        }
    }

    #[inline(always)]
    fn probe_table(&self, t1: u32, t2: u32, idx: usize) -> u32 {
        if !self.buckets.is_empty() {
            return self.probe_bucket_best(Self::pack_key(t1, t2), idx);
        }
        let mut idx = idx;
        let key = Self::key(t1, t2);
        loop {
            let e = unsafe { *self.entries.get_unchecked(idx) };
            if e.key == key {
                return e.rank;
            }
            if e.key == 0 {
                return u32::MAX;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Branch-free bucket prefetch for callers guaranteed `!self.buckets.is_empty()`.
    #[inline(always)]
    unsafe fn prefetch_bucket_packed(&self, b: usize) {
        debug_assert!(!self.buckets.is_empty());
        let p = self.buckets.as_ptr().add(b) as *const u8;
        crate::chunk_table::prefetch(p);
    }

    #[cold]
    #[inline(never)]
    fn probe_dense_overflow(&self, t1: u32, t2: u32) -> u32 {
        if !self.buckets.is_empty() {
            let kh = Self::pack_key(t1, t2);
            let h = Self::hash_packed(kh);
            return self.probe_bucket_best(kh, self.bucket_of(t1, t2, h));
        }
        let key = Self::key(t1, t2);
        let h = Self::hash_key(key);
        self.probe_table(t1, t2, (h >> self.shift) as usize)
    }

    #[inline(always)]
    pub fn lookup_rank(&self, t1: u32, t2: u32) -> u32 {
        let d1 = self.dense_slot(t1);
        let d2 = self.dense_slot(t2);
        if (d1 | d2) < DENSE_N {
            // SAFETY: d1, d2 < DENSE_N, so index < dense.len().
            return unsafe { self.lookup_dense_at(d1, d2, t1, t2) };
        } else if !self.can_merge(t1, t2) {
            return u32::MAX;
        }
        if !self.buckets.is_empty() {
            let kh = Self::pack_key(t1, t2);
            let h = Self::hash_packed(kh);
            let b = self.bucket_of(t1, t2, h);
            if !self.bloom_may_contain_b(h, b) {
                return u32::MAX;
            }
            return self.probe_bucket_best(kh, b);
        }
        let h = Self::hash_key(Self::key(t1, t2));
        if !self.bloom_may_contain(h) {
            return u32::MAX;
        }
        self.probe_table(t1, t2, (h >> self.shift) as usize)
    }

    #[inline(always)]
    fn lookup(&self, t1: u32, t2: u32) -> (u32, u32) {
        let r = self.lookup_rank(t1, t2);
        if r == u32::MAX {
            (u32::MAX, 0)
        } else {
            (r, self.target(r))
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,bmi1,bmi2")]
    unsafe fn verify_self_enc_avx512(
        &self,
        byte_arena: &[u8],
        byte_span: &[(u32, u32)],
        prod: &[(u32, u32, u32)],
        start: usize,
        out: &mut [bool],
    ) {
        self.verify_self_enc_inner(byte_arena, byte_span, prod, start, out, |kh, b| {
            self.probe_bucket_avx512(kh, b)
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn verify_self_enc_avx2(
        &self,
        byte_arena: &[u8],
        byte_span: &[(u32, u32)],
        prod: &[(u32, u32, u32)],
        start: usize,
        out: &mut [bool],
    ) {
        self.verify_self_enc_inner(byte_arena, byte_span, prod, start, out, |kh, b| {
            self.probe_bucket_avx2(kh, b)
        });
    }

    #[inline(always)]
    fn verify_self_enc_inner(
        &self,
        byte_arena: &[u8],
        byte_span: &[(u32, u32)],
        prod: &[(u32, u32, u32)],
        start: usize,
        out: &mut [bool],
        probe: impl Fn(u64, usize) -> u32,
    ) {
        const LEAF: u32 = u32::MAX;
        const AMBIG: u32 = u32::MAX - 1;
        let packed = !self.buckets.is_empty();
        let lookup_fast = |t1: u32, t2: u32| -> u32 {
            let d1 = self.dense_slot(t1);
            let d2 = self.dense_slot(t2);
            if (d1 | d2) < DENSE_N {
                return unsafe { self.lookup_dense_at(d1, d2, t1, t2) };
            } else if !self.can_merge(t1, t2) {
                return u32::MAX;
            }
            if packed {
                let kh = Self::pack_key(t1, t2);
                let h = Self::hash_packed(kh);
                let b = self.bucket_of(t1, t2, h);
                if !self.bloom_may_contain_b(h, b) {
                    return u32::MAX;
                }
                return probe(kh, b);
            }
            let h = Self::hash_key(Self::key(t1, t2));
            if !self.bloom_may_contain(h) {
                return u32::MAX;
            }
            self.probe_table(t1, t2, (h >> self.shift) as usize)
        };
        for (off, dst) in out.iter_mut().enumerate() {
            let tg = (start + off) as u32;
            let (t1, t2, r) = prod[tg as usize];
            if r >= AMBIG {
                *dst = false;
                continue;
            }
            let (o1, l1) = byte_span[t1 as usize];
            let (o2, l2) = byte_span[t2 as usize];
            let (og, lg) = byte_span[tg as usize];
            if l1 == 0 || l2 == 0 || l1 + l2 != lg || (lg as usize) > crate::chunk_table::MAX_KEY {
                *dst = false;
                continue;
            }
            if byte_arena[o1 as usize..(o1 + l1) as usize]
                != byte_arena[og as usize..(og + l1) as usize]
                || byte_arena[o2 as usize..(o2 + l2) as usize]
                    != byte_arena[(og + l1) as usize..(og + lg) as usize]
            {
                *dst = false;
                continue;
            }
            let root_r = lookup_fast(t1, t2);
            if root_r != r || self.target(root_r) != tg {
                *dst = false;
                continue;
            }
            let mut u_tok = [0u32; 16];
            let mut u_nxt = [0u32; 16];
            let mut nu = 0usize;
            let mut cur = t1;
            let mut nxt_r = r;
            let mut ok = true;
            loop {
                if nu >= 16 {
                    ok = false;
                    break;
                }
                u_tok[nu] = cur;
                u_nxt[nu] = nxt_r;
                nu += 1;
                let (_, rc, cr) = prod[cur as usize];
                if cr == LEAF {
                    break;
                }
                if cr == AMBIG || cr >= nxt_r {
                    ok = false;
                    break;
                }
                cur = rc;
                nxt_r = cr;
            }
            if !ok {
                *dst = false;
                continue;
            }
            let mut v_tok = [0u32; 16];
            let mut v_nxt = [0u32; 16];
            let mut nv = 0usize;
            let mut cur = t2;
            let mut nxt_r = r;
            loop {
                if nv >= 16 {
                    ok = false;
                    break;
                }
                v_tok[nv] = cur;
                v_nxt[nv] = nxt_r;
                nv += 1;
                let (lc, _, cr) = prod[cur as usize];
                if cr == LEAF {
                    break;
                }
                if cr == AMBIG || cr >= nxt_r {
                    ok = false;
                    break;
                }
                cur = lc;
                nxt_r = cr;
            }
            if !ok {
                *dst = false;
                continue;
            }
            let mut i = nu - 1;
            let mut j = nv - 1;
            while (i | j) != 0 {
                let lu = u_nxt[i];
                let rv = v_nxt[j];
                let mr = lookup_fast(u_tok[i], v_tok[j]);
                if lu <= rv {
                    if mr < lu {
                        ok = false;
                        break;
                    }
                    i -= 1;
                } else {
                    if mr <= rv {
                        ok = false;
                        break;
                    }
                    j -= 1;
                }
            }
            *dst = ok;
        }
    }

    /// Target-feature-specialized batch DAG self-encoding verifier for `build_chunk_table`:
    /// verifies tokens `start..start+out.len()` in one SIMD-dispatched loop (eliminating
    /// ~740K per-probe runtime `bpe_x86_tier()` dispatches and out-of-line bucket calls).
    pub fn verify_self_enc_range(
        &self,
        byte_arena: &[u8],
        byte_span: &[(u32, u32)],
        prod: &[(u32, u32, u32)],
        start: usize,
        out: &mut [bool],
    ) {
        #[cfg(target_arch = "aarch64")]
        {
            self.verify_self_enc_inner(byte_arena, byte_span, prod, start, out, |kh, b| unsafe {
                self.probe_bucket_neon(kh, b)
            });
        }
        #[cfg(target_arch = "x86_64")]
        {
            match bpe_x86_tier() {
                3 => unsafe { self.verify_self_enc_avx512(byte_arena, byte_span, prod, start, out) },
                2 => unsafe { self.verify_self_enc_avx2(byte_arena, byte_span, prod, start, out) },
                _ => self.verify_self_enc_inner(byte_arena, byte_span, prod, start, out, |kh, b| {
                    self.probe_bucket_scalar(kh, b)
                }),
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            self.verify_self_enc_inner(byte_arena, byte_span, prod, start, out, |kh, b| {
                self.probe_bucket_scalar(kh, b)
            });
        }
    }
}

const NONE: u32 = u32::MAX;

/// Precomputed priority jump-tables for the O(n) streaming BPE merger.
/// (The streaming algorithm — tuetoken's "original" state machine — is used as a
/// fallback for long chunks, where the scan-and-merge in `merge` degrades to
/// O(n^2). For short post-pretokenization chunks, `merge` is faster.)
pub struct StreamTables {
    merges: Vec<(u32, u32, u32)>,
    initial_dest: Vec<u32>,     // token -> first (highest-priority) merge with this token1, or NONE
    next_token1_dest: Vec<u32>, // merge i -> next merge (index > i) with the same token1
    next_target_dest: Vec<u32>, // merge i -> first merge (index > i) with token1 == target_of_i
}

impl StreamTables {
    pub fn new(merges: &[(u32, u32, u32)], vocab_size: usize) -> Self {
        let nm = merges.len();
        // For each token value, the ascending list of merge indices where it is
        // token1 (ascending because we append in merge-index = priority order).
        let mut by_token1: Vec<Vec<u32>> = vec![Vec::new(); vocab_size];
        for (i, &(t1, _, _)) in merges.iter().enumerate() {
            if (t1 as usize) < vocab_size {
                by_token1[t1 as usize].push(i as u32);
            }
        }
        let mut initial_dest = vec![NONE; vocab_size];
        for (t, list) in by_token1.iter().enumerate() {
            if let Some(&f) = list.first() {
                initial_dest[t] = f;
            }
        }
        let mut next_token1_dest = vec![NONE; nm];
        for list in &by_token1 {
            for w in 0..list.len() {
                next_token1_dest[list[w] as usize] =
                    if w + 1 < list.len() { list[w + 1] } else { NONE };
            }
        }
        let mut next_target_dest = vec![NONE; nm];
        for (i, &(_, _, target)) in merges.iter().enumerate() {
            if (target as usize) < vocab_size {
                let list = &by_token1[target as usize];
                let pos = list.partition_point(|&x| x <= i as u32); // first index > i
                if pos < list.len() {
                    next_target_dest[i] = list[pos];
                }
            }
        }
        StreamTables {
            merges: merges.to_vec(),
            initial_dest,
            next_token1_dest,
            next_target_dest,
        }
    }

    #[inline]
    fn dest_for(&self, token: u32) -> u32 {
        let t = token as usize;
        if t < self.initial_dest.len() {
            self.initial_dest[t]
        } else {
            NONE
        }
    }

    /// Process one (token, destination) into `state`, emitting completed tokens
    /// to `out`. Iterative (an explicit `todo` stack) so deep merge chains can't
    /// blow the call stack on long inputs.
    fn push_token(&self, token: u32, dest: u32, state: &mut Vec<u32>,
                  todo: &mut Vec<(u32, u32)>, out: &mut Vec<u32>) {
        todo.clear();
        todo.push((token, dest));
        while let Some((tok, d)) = todo.pop() {
            match state.last().copied() {
                None => {
                    if d == NONE {
                        out.push(tok);
                    } else {
                        state.push(d);
                    }
                }
                Some(next) => {
                    if d != NONE && d < next {
                        state.push(d);
                    } else {
                        state.pop();
                        let (t1, t2, target) = self.merges[next as usize];
                        if tok == t2 {
                            todo.push((target, self.next_target_dest[next as usize]));
                        } else {
                            // process token1's fall-through first, then re-process tok
                            todo.push((tok, d));
                            todo.push((t1, self.next_token1_dest[next as usize]));
                        }
                    }
                }
            }
        }
    }

    fn flush(&self, state: &mut Vec<u32>, todo: &mut Vec<(u32, u32)>, out: &mut Vec<u32>) {
        while let Some(next) = state.pop() {
            let (t1, _, _) = self.merges[next as usize];
            self.push_token(t1, self.next_token1_dest[next as usize], state, todo, out);
        }
    }

    /// Streaming BPE of one chunk: O(chunk length). Appends merged tokens to `out`.
    pub fn merge_into(&self, tokens: &[u32], out: &mut Vec<u32>,
                      state: &mut Vec<u32>, todo: &mut Vec<(u32, u32)>) {
        state.clear();
        for &tok in tokens {
            let dest = self.dest_for(tok);
            self.push_token(tok, dest, state, todo, out);
        }
        self.flush(state, todo, out);
    }
}

/// Apply BPE merges to `tokens` in place. `pairs` is reusable scratch.
/// Scan-and-merge BPE with cached pair ranks. Each pass applies every pair of the
/// current lowest rank (left-to-right, non-overlapping). Instead of re-hashing all
/// n-1 pairs every pass, we keep each pair's rank and only recompute the few pairs
/// a merge actually changed (its neighbours); unchanged pairs reuse their cached
/// rank. Cuts hash lookups from O(passes * n) to ~O(n) — the win on merge text.
///
/// Returns `true` if the result equals canonical (HF/tiktoken) BPE. Applying every
/// lowest-rank pair in one pass equals canonical ONLY while the per-pass applied
/// rank is non-decreasing: if merging pair `(a,b)->t` at rank r creates a pair of
/// rank < r (a "rank inversion", e.g. gemma's whitespace-run tokens where
/// `(30-run)+(1-run)->31-run` has a far lower rank than `(1)+(1)->2`), canonical
/// would pursue that lower pair first, growing one token, while this batch merges
/// all `(a,b)` together. We detect that for FREE (the next pass's min drops below
/// the applied min), bail immediately, and let the caller redo the chunk with
/// `merge_canonical`. On monotonic vocabularies (every trained BPE) this never
/// fires, so the hot path is unchanged.
///
/// `ranks`/`nrank`: pair-rank buffers (ping-ponged). `ntok`: next tokens. `src`:
/// for each next token, its old index, or -1 if it was just merged.
const MAX_SMALL: usize = 64;

const INIT_PREV: [u8; MAX_SMALL + 1] = {
    let mut a = [0u8; MAX_SMALL + 1];
    a[0] = MAX_SMALL as u8;
    let mut i = 1;
    while i <= MAX_SMALL {
        a[i] = (i - 1) as u8;
        i += 1;
    }
    a
};

const INIT_NEXT: [u8; MAX_SMALL] = {
    let mut a = [0u8; MAX_SMALL];
    let mut i = 0;
    while i < MAX_SMALL {
        a[i] = (i + 1) as u8;
        i += 1;
    }
    a
};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn bpe_x86_tier() -> u8 {
    use std::sync::atomic::{AtomicU8, Ordering};
    static TIER: AtomicU8 = AtomicU8::new(0);
    let t = TIER.load(Ordering::Relaxed);
    if t != 0 {
        return t;
    }
    let detected = if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
    {
        3
    } else if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
    {
        2
    } else if std::is_x86_feature_detected!("bmi1") {
        1
    } else {
        4
    };
    TIER.store(detected, Ordering::Relaxed);
    detected
}

/// Stack doubly-linked-list canonical BPE merge with frequency-ranked `dense`
/// slots (`did[64]` unpacked from `targets[rank]` in 1 load), stack `lr[65]`
/// sentinel cache, overlapped `dense`/`bloom` loads, OOO latency-hiding 2-way
/// ILP `active: u64` min-reduction, and 64B cache-line SIMD bucket probing.
///
/// Optional arguments (the three-argument form is the production setting):
/// - `$two_pass(n, sparse, gated) -> bool`: look the initial pairs up in two
///   passes (see `small_two_pass`) instead of the single branchy pass;
/// - `$early_prefetch`: in the merge loop, start fetching a non-dense pair's
///   bucket line together with its Bloom word, so a Bloom hit's probe does not
///   wait for a second serial cache miss (production: `SMALL_EARLY_PREFETCH`);
/// - `$alive_gather`: gather the result from a bitmask of live positions
///   instead of walking `next[]` (a chain of dependent loads).
/// None of them changes which merges run or their order.
macro_rules! merge_small_ll_body {
    ($tokens:expr, $map:expr, $probe:ident) => {
        merge_small_ll_body!($tokens, $map, $probe, small_two_pass, SMALL_EARLY_PREFETCH, true)
    };
    ($tokens:expr, $map:expr, $probe:ident, $two_pass:expr, $early_prefetch:expr, $alive_gather:expr) => {{
        let n = $tokens.len();
        debug_assert!((2..=MAX_SMALL).contains(&n) && !$map.buckets.is_empty());
        if n == 2 {
            let t0 = *$tokens.get_unchecked(0);
            let t1 = *$tokens.get_unchecked(1);
            let d0 = $map.dense_slot(t0);
            let d1 = $map.dense_slot(t1);
            let r = if (d0 | d1) < DENSE_N {
                $map.lookup_dense_at(d0, d1, t0, t1)
            } else if $map.can_merge(t0, t1) {
                let kh = MergeMap::pack_key(t0, t1);
                let h = MergeMap::hash_packed(kh);
                let b = $map.bucket_of(t0, t1, h);
                if $map.bloom_may_contain_b(h, b) { $map.$probe(kh, b) } else { u32::MAX }
            } else {
                u32::MAX
            };
            if r != u32::MAX {
                *$tokens.get_unchecked_mut(0) = $map.target(r);
                $tokens.truncate(1);
            }
            return;
        }
        if n == 3 {
            let t0 = *$tokens.get_unchecked(0);
            let t1 = *$tokens.get_unchecked(1);
            let t2 = *$tokens.get_unchecked(2);
            let d0 = $map.dense_slot(t0);
            let d1 = $map.dense_slot(t1);
            let d2 = $map.dense_slot(t2);
            let (r0, r1) = if (d0 | d1 | d2) < DENSE_N {
                let dp = $map.dense.as_ptr();
                let v0 = *dp.add(((d0 as usize) << DENSE_BITS) | (d1 as usize));
                let v1 = *dp.add(((d1 as usize) << DENSE_BITS) | (d2 as usize));
                ($map.decode_dense(v0, t0, t1), $map.decode_dense(v1, t1, t2))
            } else {
                let r0 = if (d0 | d1) < DENSE_N {
                    $map.lookup_dense_at(d0, d1, t0, t1)
                } else if $map.can_merge(t0, t1) {
                    let kh = MergeMap::pack_key(t0, t1);
                    let h = MergeMap::hash_packed(kh);
                    let b = $map.bucket_of(t0, t1, h);
                    if $map.bloom_may_contain_b(h, b) { $map.$probe(kh, b) } else { u32::MAX }
                } else {
                    u32::MAX
                };
                let r1 = if (d1 | d2) < DENSE_N {
                    $map.lookup_dense_at(d1, d2, t1, t2)
                } else if $map.can_merge(t1, t2) {
                    let kh = MergeMap::pack_key(t1, t2);
                    let h = MergeMap::hash_packed(kh);
                    let b = $map.bucket_of(t1, t2, h);
                    if $map.bloom_may_contain_b(h, b) { $map.$probe(kh, b) } else { u32::MAX }
                } else {
                    u32::MAX
                };
                (r0, r1)
            };
            if r0 == u32::MAX && r1 == u32::MAX {
                return;
            }
            let (a, b) = if r0 <= r1 {
                ($map.target(r0), t2)
            } else {
                (t0, $map.target(r1))
            };
            let r2 = $map.lookup_rank(a, b);
            if r2 != u32::MAX {
                *$tokens.get_unchecked_mut(0) = $map.target(r2);
                $tokens.truncate(1);
            } else {
                *$tokens.get_unchecked_mut(0) = a;
                *$tokens.get_unchecked_mut(1) = b;
                $tokens.truncate(2);
            }
            return;
        }
        let mut tok_buf = std::mem::MaybeUninit::<[u32; MAX_SMALL]>::uninit();
        let mut did_buf = std::mem::MaybeUninit::<[u16; MAX_SMALL]>::uninit();
        let mut lr_buf = std::mem::MaybeUninit::<[u8; MAX_SMALL + 1]>::uninit();
        let tok = tok_buf.as_mut_ptr() as *mut u32;
        let did = did_buf.as_mut_ptr() as *mut u16;
        let lr = lr_buf.as_mut_ptr() as *mut u8;
        let mut or_did = 0u32;
        // Symbols outside `dense`, and adjacent pairs `can_lr` rules out (the
        // count starts at -1: `lr_prev = 0` makes symbol 0 count as gated).
        let mut n_sparse = 0usize;
        let mut n_gated = usize::MAX;
        let mut lr_prev = 0u8;
        for i in 0..n {
            let t = *$tokens.get_unchecked(i);
            let d = $map.dense_slot(t);
            let l = $map.lr_bits(t);
            *tok.add(i) = t;
            *did.add(i) = d.min(DENSE_N) as u16;
            *lr.add(i) = l;
            or_did |= d;
            n_sparse += (d >= DENSE_N) as usize;
            n_gated = n_gated.wrapping_add(((lr_prev & 1) & (l >> 1) == 0) as usize);
            lr_prev = l;
        }
        let nr = n - 1;
        let mut rnk_buf = std::mem::MaybeUninit::<[u32; MAX_SMALL]>::uninit();
        let rnk = rnk_buf.as_mut_ptr() as *mut u32;
        let mut best = u32::MAX;
        let mut active = 0u64;
        if or_did < DENSE_N {
            let dense = $map.dense.as_ptr();
            if !$map.has_dense_overflow {
                let mut d0 = *did as usize;
                for i in 0..nr {
                    let d1 = *did.add(i + 1) as usize;
                    let v = *dense.add((d0 << DENSE_BITS) | d1);
                    let valid = v != DENSE_NONE;
                    let p = ((v as u32) << 6) | (i as u32);
                    *rnk.add(i) = p;
                    active |= (valid as u64) << i;
                    best = best.min(if valid { p } else { u32::MAX });
                    d0 = d1;
                }
            } else {
                let mut d0 = *did as usize;
                for i in 0..nr {
                    let d1 = *did.add(i + 1) as usize;
                    let v = *dense.add((d0 << DENSE_BITS) | d1);
                    let r = if v < DENSE_OVERFLOW {
                        v as u32
                    } else if v == DENSE_NONE {
                        u32::MAX
                    } else {
                        $map.probe_dense_overflow(*tok.add(i), *tok.add(i + 1))
                    };
                    let valid = r != u32::MAX;
                    let p = (r << 6) | (i as u32);
                    *rnk.add(i) = p;
                    active |= (valid as u64) << i;
                    best = best.min(if valid { p } else { u32::MAX });
                    d0 = d1;
                }
            }
        } else if $two_pass(n, n_sparse, n_gated) {
            // Mostly non-dense chunk with many can_lr-impossible pairs (CJK and the
            // like, see `small_two_pass`): two passes over the pairs instead of
            // one branchy pass. Pass 1 has no data-dependent branch: every pair
            // issues one `dense` load and one `bloom` load (a pair that is not in
            // `dense` reads the hot entry 0 and is masked out; a pair that is in
            // `dense` reads the hot bloom word 0), so all of the chunk's loads are
            // in flight at once and the dense / can_lr / bloom outcomes no longer
            // feed mispredicted branches. Pass 2 probes the buckets of the Bloom
            // survivors only. Every pair gets exactly the rank `lookup_rank` gives
            // it, so the result is unchanged.
            let mut kh_buf = std::mem::MaybeUninit::<[u64; MAX_SMALL]>::uninit();
            let mut bk_buf = std::mem::MaybeUninit::<[u32; MAX_SMALL]>::uninit();
            let khs = kh_buf.as_mut_ptr() as *mut u64;
            let bks = bk_buf.as_mut_ptr() as *mut u32;
            let dp = $map.dense.as_ptr();
            let blp = $map.bloom.as_ptr();
            let mut cand = 0u64;
            for i in 0..nr {
                let t0 = *tok.add(i);
                let t1 = *tok.add(i + 1);
                let d0 = *did.add(i) as u32;
                let d1 = *did.add(i + 1) as u32;
                let in_dense = (d0 | d1) < DENSE_N;
                let gate = ((*lr.add(i) & 1) & (*lr.add(i + 1) >> 1)) != 0;
                let kh = MergeMap::pack_key(t0, t1);
                let h = MergeMap::hash_packed(kh);
                let b = if in_dense { 0 } else { $map.bucket_of(t0, t1, h) };
                let w = *blp.add(b);
                let di = if in_dense { ((d0 as usize) << DENSE_BITS) | (d1 as usize) } else { 0 };
                let dv = *dp.add(di);
                let dv = if in_dense { dv } else { DENSE_NONE };
                cand |= ((!in_dense & gate & MergeMap::bloom_hit(w, h)) as u64) << i;
                *khs.add(i) = kh;
                *bks.add(i) = b as u32;
                let r = if dv < DENSE_OVERFLOW {
                    dv as u32
                } else if dv == DENSE_NONE {
                    u32::MAX
                } else {
                    $map.probe_dense_overflow(t0, t1)
                };
                let valid = r != u32::MAX;
                let p = (r << 6) | (i as u32);
                *rnk.add(i) = p;
                active |= (valid as u64) << i;
                best = best.min(if valid { p } else { u32::MAX });
            }
            while cand != 0 {
                let i = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let r = $map.$probe(*khs.add(i), *bks.add(i) as usize);
                if r != u32::MAX {
                    let p = (r << 6) | (i as u32);
                    *rnk.add(i) = p;
                    active |= 1u64 << i;
                    best = best.min(p);
                }
            }
        } else {
            for i in 0..nr {
                let t0 = *tok.add(i);
                let t1 = *tok.add(i + 1);
                let d0 = *did.add(i) as u32;
                let d1 = *did.add(i + 1) as u32;
                let r = if (d0 | d1) < DENSE_N {
                    $map.lookup_dense_at(d0, d1, t0, t1)
                } else if ((*lr.add(i) & 1) & (*lr.add(i + 1) >> 1)) != 0 {
                    let kh = MergeMap::pack_key(t0, t1);
                    let h = MergeMap::hash_packed(kh);
                    let b = $map.bucket_of(t0, t1, h);
                    if $map.bloom_may_contain_b(h, b) {
                        $map.$probe(kh, b)
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                };
                let valid = r != u32::MAX;
                let p = (r << 6) | (i as u32);
                *rnk.add(i) = p;
                active |= (valid as u64) << i;
                best = best.min(if valid { p } else { u32::MAX });
            }
        }
        if active == 0 {
            return;
        }
        // Sentinels: prev[0] == MAX_SMALL and next[last] == n both map to lr == 0.
        *lr.add(n) = 0;
        *lr.add(MAX_SMALL) = 0;
        let mut prev_buf = std::mem::MaybeUninit::<[u8; MAX_SMALL + 1]>::uninit();
        let mut next_buf = std::mem::MaybeUninit::<[u8; MAX_SMALL]>::uninit();
        let prev = prev_buf.as_mut_ptr() as *mut u8;
        let next = next_buf.as_mut_ptr() as *mut u8;
        if n <= 16 {
            std::ptr::copy_nonoverlapping(INIT_PREV.as_ptr(), prev, 16);
            std::ptr::copy_nonoverlapping(INIT_NEXT.as_ptr(), next, 16);
        } else if n <= 32 {
            std::ptr::copy_nonoverlapping(INIT_PREV.as_ptr(), prev, 32);
            std::ptr::copy_nonoverlapping(INIT_NEXT.as_ptr(), next, 32);
        } else {
            std::ptr::copy_nonoverlapping(INIT_PREV.as_ptr(), prev, 64);
            std::ptr::copy_nonoverlapping(INIT_NEXT.as_ptr(), next, 64);
        }
        // Live positions, for the final gather (no dependent `next[]` walk).
        let mut alive: u64 = if n == MAX_SMALL { !0 } else { (1u64 << n) - 1 };
        loop {
            let rank = best >> 6;
            let bi = (best & 63) as usize;
            let (merged, mdid, mlr) = $map.target_did_lr_unchecked(rank);
            let r = *next.add(bi) as usize;
            let rr = *next.add(r) as usize;
            alive &= !(1u64 << r);
            *tok.add(bi) = merged;
            *did.add(bi) = mdid as u16;
            *next.add(bi) = rr as u8;
            *prev.add(rr) = bi as u8;
            if (bi | (rr ^ n)) == 0 {
                break;
            }
            let l = *prev.add(bi) as usize;
            active &= !((1u64 << r) | (1u64 << bi) | 1u64.wrapping_shl(l as u32));
            *lr.add(bi) = mlr;
            let (rl, rr_val) = if mlr != 0 {
                let do_l = ((mlr >> 1) & *lr.add(l) & 1) != 0;
                let do_r = (mlr & (*lr.add(rr) >> 1) & 1) != 0;
                if do_l && do_r {
                    let tl = *tok.add(l);
                    let tr = *tok.add(rr);
                    let dl_did = *did.add(l) as u32;
                    let dr_did = *did.add(rr) as u32;
                    if (mdid | dl_did | dr_did) < DENSE_N {
                        let dp = $map.dense.as_ptr();
                        let vl = *dp.add(((dl_did as usize) << DENSE_BITS) | (mdid as usize));
                        let vr = *dp.add(((mdid as usize) << DENSE_BITS) | (dr_did as usize));
                        ($map.decode_dense(vl, tl, merged), $map.decode_dense(vr, merged, tr))
                    } else if (dl_did | mdid) < DENSE_N {
                        let kh_r = MergeMap::pack_key(merged, tr);
                        let hr = MergeMap::hash_packed(kh_r);
                        let b_r = $map.bucket_of(merged, tr, hr);
                        if $early_prefetch {
                            $map.prefetch_bucket_packed(b_r);
                        }
                        let wr = *$map.bloom.get_unchecked(b_r);
                        let vl = *$map.dense.get_unchecked(((dl_did as usize) << DENSE_BITS) | (mdid as usize));
                        let rl = $map.decode_dense(vl, tl, merged);
                        let rr_v = if MergeMap::bloom_hit(wr, hr) {
                            $map.$probe(kh_r, b_r)
                        } else {
                            u32::MAX
                        };
                        (rl, rr_v)
                    } else if (mdid | dr_did) < DENSE_N {
                        let kh_l = MergeMap::pack_key(tl, merged);
                        let hl = MergeMap::hash_packed(kh_l);
                        let b_l = $map.bucket_of(tl, merged, hl);
                        if $early_prefetch {
                            $map.prefetch_bucket_packed(b_l);
                        }
                        let wl = *$map.bloom.get_unchecked(b_l);
                        let vr = *$map.dense.get_unchecked(((mdid as usize) << DENSE_BITS) | (dr_did as usize));
                        let rr_v = $map.decode_dense(vr, merged, tr);
                        let rl = if MergeMap::bloom_hit(wl, hl) {
                            $map.$probe(kh_l, b_l)
                        } else {
                            u32::MAX
                        };
                        (rl, rr_v)
                    } else {
                        let kh_l = MergeMap::pack_key(tl, merged);
                        let kh_r = MergeMap::pack_key(merged, tr);
                        let hl = MergeMap::hash_packed(kh_l);
                        let hr = MergeMap::hash_packed(kh_r);
                        let b_l = $map.bucket_of(tl, merged, hl);
                        if $early_prefetch {
                            $map.prefetch_bucket_packed(b_l);
                        }
                        let b_r = $map.bucket_of(merged, tr, hr);
                        if $early_prefetch {
                            $map.prefetch_bucket_packed(b_r);
                        }
                        let bp = $map.bloom.as_ptr();
                        let wl = *bp.add(b_l);
                        let wr = *bp.add(b_r);
                        let ok_l = MergeMap::bloom_hit(wl, hl);
                        let ok_r = MergeMap::bloom_hit(wr, hr);
                        if ok_l && ok_r {
                            if !$early_prefetch {
                                $map.prefetch_bucket_packed(b_r);
                            }
                            ($map.$probe(kh_l, b_l), $map.$probe(kh_r, b_r))
                        } else {
                            (
                                if ok_l { $map.$probe(kh_l, b_l) } else { u32::MAX },
                                if ok_r { $map.$probe(kh_r, b_r) } else { u32::MAX },
                            )
                        }
                    }
                } else if do_l {
                    let tl = *tok.add(l);
                    let dl_did = *did.add(l) as u32;
                    let rl = if (dl_did | mdid) < DENSE_N {
                        $map.lookup_dense_at(dl_did, mdid, tl, merged)
                    } else {
                        let kh_l = MergeMap::pack_key(tl, merged);
                        let hl = MergeMap::hash_packed(kh_l);
                        let b_l = $map.bucket_of(tl, merged, hl);
                        if $early_prefetch {
                            $map.prefetch_bucket_packed(b_l);
                        }
                        if $map.bloom_may_contain_b(hl, b_l) {
                            $map.$probe(kh_l, b_l)
                        } else {
                            u32::MAX
                        }
                    };
                    (rl, u32::MAX)
                } else if do_r {
                    let tr = *tok.add(rr);
                    let dr_did = *did.add(rr) as u32;
                    let rr_v = if (mdid | dr_did) < DENSE_N {
                        $map.lookup_dense_at(mdid, dr_did, merged, tr)
                    } else {
                        let kh_r = MergeMap::pack_key(merged, tr);
                        let hr = MergeMap::hash_packed(kh_r);
                        let b_r = $map.bucket_of(merged, tr, hr);
                        if $early_prefetch {
                            $map.prefetch_bucket_packed(b_r);
                        }
                        if $map.bloom_may_contain_b(hr, b_r) {
                            $map.$probe(kh_r, b_r)
                        } else {
                            u32::MAX
                        }
                    };
                    (u32::MAX, rr_v)
                } else {
                    (u32::MAX, u32::MAX)
                }
            } else {
                (u32::MAX, u32::MAX)
            };
            // OOO latency-hiding 2-way ILP min-reduction of untouched `active`.
            let mut m = active;
            best = if m != 0 {
                let i0 = m.trailing_zeros() as usize;
                m &= m - 1;
                let mut b0 = *rnk.add(i0);
                if m != 0 {
                    let i1 = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let mut b1 = *rnk.add(i1);
                    while m != 0 {
                        let ia = m.trailing_zeros() as usize;
                        m &= m - 1;
                        b0 = b0.min(*rnk.add(ia));
                        if m == 0 {
                            break;
                        }
                        let ib = m.trailing_zeros() as usize;
                        m &= m - 1;
                        b1 = b1.min(*rnk.add(ib));
                    }
                    b0.min(b1)
                } else {
                    b0
                }
            } else {
                u32::MAX
            };
            if rl != u32::MAX {
                let p = (rl << 6) | (l as u32);
                *rnk.add(l) = p;
                active |= 1u64 << l;
                best = best.min(p);
            }
            if rr_val != u32::MAX {
                let p = (rr_val << 6) | (bi as u32);
                *rnk.add(bi) = p;
                active |= 1u64 << bi;
                best = best.min(p);
            }
            if active == 0 {
                break;
            }
        }
        $tokens.clear();
        let mut wp = $tokens.as_mut_ptr();
        if $alive_gather {
            let mut a = alive;
            while a != 0 {
                *wp = *tok.add(a.trailing_zeros() as usize);
                wp = wp.add(1);
                a &= a - 1;
            }
        } else {
            let mut cur = 0usize;
            while cur < n {
                *wp = *tok.add(cur);
                wp = wp.add(1);
                cur = *next.add(cur) as usize;
            }
        }
        $tokens.set_len(wp.offset_from($tokens.as_ptr()) as usize);
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,bmi1,bmi2")]
unsafe fn merge_small_ll_avx512(tokens: &mut Vec<u32>, map: &MergeMap) {
    merge_small_ll_body!(tokens, map, probe_bucket_avx512)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn merge_small_ll_avx2(tokens: &mut Vec<u32>, map: &MergeMap) {
    merge_small_ll_body!(tokens, map, probe_bucket_avx2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1")]
unsafe fn merge_small_ll_bmi1(tokens: &mut Vec<u32>, map: &MergeMap) {
    merge_small_ll_body!(tokens, map, probe_bucket_scalar)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn merge_small_ll_default(tokens: &mut Vec<u32>, map: &MergeMap) {
    merge_small_ll_body!(tokens, map, probe_bucket_neon)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn merge_small_ll_default(tokens: &mut Vec<u32>, map: &MergeMap) {
    merge_small_ll_body!(tokens, map, probe_bucket_scalar)
}

/// Pair-lookup choice for a small chunk that is not all-dense (`n` symbols,
/// `sparse` of them outside `dense`, `gated` adjacent pairs ruled out by
/// `can_lr`): the two-pass lookup when at least half the symbols are sparse and
/// at least 1/8 of the pairs are impossible. Those chunks (CJK and the like)
/// have many negative pairs whose outcome the single pass's branches cannot
/// predict; mostly-dense chunks, and sparse chunks whose pairs mostly do merge
/// (Cyrillic or Arabic on vocabs without them in `dense`), predict well and
/// keep the single pass.
#[inline(always)]
fn small_two_pass(n: usize, sparse: usize, gated: usize) -> bool {
    2 * sparse >= n && 8 * gated >= n
}

/// Early bucket prefetch in the small kernel's merge loop. It also fetches the
/// bucket line of every Bloom-negative pair; that measured as a small gain on
/// aarch64 (Apple M4), the only target it has been measured on, so other
/// targets keep the previous version's prefetch placement.
const SMALL_EARLY_PREFETCH: bool = cfg!(target_arch = "aarch64");

#[cfg(test)]
thread_local! {
    /// Test-only override of the small kernel's knobs for in-process A/B runs:
    /// `two_pass_mode | (early_prefetch << 8) | (alive_gather << 9)` with mode
    /// 0 = never two-pass, 1 = always, 2 = `small_two_pass` (all knobs off is
    /// the previous version); `usize::MAX` = no override. Per thread, so tests
    /// that run in parallel never see each other's setting.
    pub(crate) static SMALL_KNOBS: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}
#[cfg(test)]
pub(crate) const SMALL_KNOBS_PREVIOUS: usize = 0;
#[cfg(test)]
pub(crate) const SMALL_KNOBS_CURRENT: usize = 2 | ((SMALL_EARLY_PREFETCH as usize) << 8) | 512;

#[cfg(test)]
#[inline]
unsafe fn merge_small_ll_knobs(tokens: &mut Vec<u32>, map: &MergeMap, mode: usize, pf: bool, ag: bool) {
    let two_pass = |n: usize, sparse: usize, gated: usize| match mode {
        0 => false,
        1 => true,
        _ => small_two_pass(n, sparse, gated),
    };
    #[cfg(target_arch = "aarch64")]
    {
        merge_small_ll_body!(tokens, map, probe_bucket_neon, two_pass, pf, ag)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        merge_small_ll_body!(tokens, map, probe_bucket_best, two_pass, pf, ag)
    }
}

#[inline]
fn merge_small_canonical(tokens: &mut Vec<u32>, map: &MergeMap) {
    #[cfg(test)]
    {
        let k = SMALL_KNOBS.with(|k| k.get());
        if k != usize::MAX {
            unsafe { merge_small_ll_knobs(tokens, map, k & 0xFF, (k >> 8) & 1 != 0, (k >> 9) & 1 != 0) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        match bpe_x86_tier() {
            3 => {
                unsafe { merge_small_ll_avx512(tokens, map) };
                return;
            }
            2 => {
                unsafe { merge_small_ll_avx2(tokens, map) };
                return;
            }
            1 => {
                unsafe { merge_small_ll_bmi1(tokens, map) };
                return;
            }
            _ => {}
        }
    }
    // SAFETY: invariants enforced by caller (`2 <= tokens.len() <= 64 && !map.buckets.is_empty()`).
    unsafe { merge_small_ll_default(tokens, map) };
}

/// Zero-copy direct byte-slice -> `out: &mut Vec<u32>` canonical BPE merge:
/// - Eliminates the 4 redundant `s.chunk` copies on every cold merge.
/// - Uses `dense_byte[(b0 << 8) | b1]` to break the `singleton -> dense` chain.
/// - Maintains a 64B stack `lr[65]` array with sentinel 0s at `n` and `MAX_SMALL`.
/// - Zero-STLF `active: u64` bitmask min-reduction with 2-way ILP unrolling.
/// - 64B cache-line 8-wide SIMD bucket probing (AVX-512F / AVX2 / NEON).
/// - Specializes `n == 1, 2, 3` with zero stack arrays or linked-list setup.
macro_rules! merge_bytes_ll_body {
    ($chunk:expr, $singleton:expr, $map:expr, $out:expr, $probe:ident) => {{
        let mut n = $chunk.len();
        debug_assert!((1..=MAX_SMALL).contains(&n) && !$map.byte_pair.is_empty());
        let cp = $chunk.as_ptr();
        if n == 1 {
            $out.push(*$singleton.get_unchecked(*cp as usize));
            return;
        }
        let bp = $map.byte_pair.as_ptr();
        if n == 2 {
            let b0 = *cp as usize;
            let b1 = *cp.add(1) as usize;
            let d = *bp.add((b0 << 8) | b1) as u16;
            if d < DENSE_OVERFLOW {
                $out.push($map.target(d as u32));
                return;
            }
            let t0 = *$singleton.get_unchecked(b0);
            let t1 = *$singleton.get_unchecked(b1);
            if d == DENSE_OVERFLOW {
                let r = $map.probe_dense_overflow(t0, t1);
                if r != u32::MAX {
                    $out.push($map.target(r));
                    return;
                }
            }
            $out.reserve(2);
            let base = $out.len();
            let wp = $out.as_mut_ptr().add(base);
            *wp = t0;
            *wp.add(1) = t1;
            $out.set_len(base + 2);
            return;
        }
        if n == 3 {
            let b0 = *cp as usize;
            let b1 = *cp.add(1) as usize;
            let b2 = *cp.add(2) as usize;
            let t0 = *$singleton.get_unchecked(b0);
            let t1 = *$singleton.get_unchecked(b1);
            let t2 = *$singleton.get_unchecked(b2);
            let d0 = *bp.add((b0 << 8) | b1) as u16;
            let d1 = *bp.add((b1 << 8) | b2) as u16;
            let r0 = if d0 < DENSE_OVERFLOW {
                d0 as u32
            } else if d0 == DENSE_NONE {
                u32::MAX
            } else {
                $map.probe_dense_overflow(t0, t1)
            };
            let r1 = if d1 < DENSE_OVERFLOW {
                d1 as u32
            } else if d1 == DENSE_NONE {
                u32::MAX
            } else {
                $map.probe_dense_overflow(t1, t2)
            };
            if r0 == u32::MAX && r1 == u32::MAX {
                $out.reserve(3);
                let base = $out.len();
                let wp = $out.as_mut_ptr().add(base);
                *wp = t0;
                *wp.add(1) = t1;
                *wp.add(2) = t2;
                $out.set_len(base + 3);
                return;
            }
            let (a, b) = if r0 <= r1 {
                ($map.target(r0), t2)
            } else {
                (t0, $map.target(r1))
            };
            let r2 = $map.lookup_rank(a, b);
            if r2 != u32::MAX {
                $out.push($map.target(r2));
            } else {
                $out.reserve(2);
                let base = $out.len();
                let wp = $out.as_mut_ptr().add(base);
                *wp = a;
                *wp.add(1) = b;
                $out.set_len(base + 2);
            }
            return;
        }
        let mut tok_buf = std::mem::MaybeUninit::<[u32; MAX_SMALL]>::uninit();
        let mut lr_buf = std::mem::MaybeUninit::<[u8; MAX_SMALL + 1]>::uninit();
        let tok = tok_buf.as_mut_ptr() as *mut u32;
        let lr = lr_buf.as_mut_ptr() as *mut u8;
        let blr = $map.byte_lr.as_ptr();
        let nr = n - 1;
        let mut rnk_buf = std::mem::MaybeUninit::<[u32; MAX_SMALL]>::uninit();
        let rnk = rnk_buf.as_mut_ptr() as *mut u32;
        let mut best = u32::MAX;
        let mut active = 0u64;
        let fast_target = $map.linear_off != u32::MAX;
        let lin_off = $map.linear_off;
        if $map.has_byte_shield {
            // Exact 2D-shielded atomic 2-byte pre-collapse: ONE 64-bit load per
            // byte fetches `(rank, shield_l2, shield_r2)`, identifying every
            // disjoint rank-dominated byte pair in one branch-free pass (~48-58%
            // of all merge steps and ~12% of all hash probes eliminated before
            // entering the merge loop!).
            let mut br_buf = std::mem::MaybeUninit::<[u32; MAX_SMALL]>::uninit();
            let br = br_buf.as_mut_ptr() as *mut u32;
            let b0 = *cp as usize;
            let b1 = *cp.add(1) as usize;
            let b2 = *cp.add(2) as usize;
            let p0 = *bp.add((b0 << 8) | b1);
            let mut p_cur = *bp.add((b1 << 8) | b2);
            let r0 = p0 as u16;
            *br = (r0 as u32) | (((p0 >> 48) as u32) << 16);
            let sr1 = (p_cur >> 32) as u16;
            let mut cmask = ((r0 < DENSE_OVERFLOW) & (r0 <= sr1)) as u64;
            let mut sl_prev = (p0 >> 16) as u16;
            let mut b_next = b2;
            for i in 1..(nr - 1) {
                let r_cur = p_cur as u16;
                *br.add(i) = (r_cur as u32) | (((p_cur >> 48) as u32) << 16);
                let b_nn = *cp.add(i + 2) as usize;
                let p_next = *bp.add((b_next << 8) | b_nn);
                let sr_next = (p_next >> 32) as u16;
                cmask |= (((r_cur < sl_prev) & (r_cur <= sr_next)) as u64) << i;
                sl_prev = (p_cur >> 16) as u16;
                p_cur = p_next;
                b_next = b_nn;
            }
            let r_last = p_cur as u16;
            *br.add(nr - 1) = (r_last as u32) | (((p_cur >> 48) as u32) << 16);
            *br.add(nr) = (DENSE_NONE as u32) | ((*blr.add(*cp.add(nr) as usize) as u32) << 18);
            cmask |= ((r_last < sl_prev) as u64) << (nr - 1);
            debug_assert_eq!(cmask & (cmask << 1), 0);

            if cmask != 0 {
                let mut m = 0usize;
                let mut i = 0usize;
                let mut or_all = 0u32;
                if fast_target {
                    while i < n {
                        let is_c = ((cmask >> i) & 1) != 0;
                        let entry = *br.add(i);
                        let tg = (entry & 0xFFFF).wrapping_add(lin_off);
                        let sb = *$singleton.get_unchecked(*cp.add(i) as usize);
                        // Force branch-free selection (avoids LLVM turning dual
                        // L1d loads into a 50/50 mispredicted branch).
                        let mask = (is_c as u32).wrapping_neg();
                        let t = (tg & mask) | (sb & !mask);
                        *tok.add(m) = t;
                        or_all |= t;
                        // Zero `can_lr` loads: bits 16..18 = pair_lr, bits 18..20 = b0_lr.
                        *lr.add(m) = ((entry >> (18 - ((is_c as u32) << 1))) & 3) as u8;
                        m += 1;
                        i += 1 + (is_c as usize);
                    }
                } else {
                    // `cmask != 0` implies at least 1 valid merge exists, so `targets[0]`
                    // is guaranteed in-bounds and hot in L1d. Clamping the `!is_c` index to
                    // 0 turns the 50/50 `if is_c` branch into a branch-free `cmov` and unlocks
                    // OOO MLP across all `targets[entry]` loads in the compaction loop!
                    debug_assert!(!$map.targets.is_empty());
                    let tp = $map.targets.as_ptr();
                    while i < n {
                        let is_c = ((cmask >> i) & 1) != 0;
                        let entry = *br.add(i);
                        let idx = if is_c { (entry & 0xFFFF) as usize } else { 0 };
                        let tg = (*tp.add(idx)) & TARGET_ID_MASK;
                        let sb = *$singleton.get_unchecked(*cp.add(i) as usize);
                        let mask = (is_c as u32).wrapping_neg();
                        let t = (tg & mask) | (sb & !mask);
                        *tok.add(m) = t;
                        or_all |= t;
                        *lr.add(m) = ((entry >> (18 - ((is_c as u32) << 1))) & 3) as u8;
                        m += 1;
                        i += 1 + (is_c as usize);
                    }
                }
                if m == 2 {
                    let a = *tok;
                    let b = *tok.add(1);
                    let r2 = if ((*lr & 1) & (*lr.add(1) >> 1)) != 0 {
                        if (a | b) < DENSE_N {
                            $map.lookup_dense(a, b)
                        } else {
                            let kh = MergeMap::pack_key(a, b);
                            let h = MergeMap::hash_packed(kh);
                            let bk = $map.bucket_of(a, b, h);
                            if $map.bloom_may_contain_b(h, bk) { $map.$probe(kh, bk) } else { u32::MAX }
                        }
                    } else {
                        u32::MAX
                    };
                    if r2 != u32::MAX {
                        $out.push(if fast_target { r2.wrapping_add(lin_off) } else { $map.target(r2) });
                    } else {
                        $out.reserve(2);
                        let base = $out.len();
                        let wp = $out.as_mut_ptr().add(base);
                        *wp = a;
                        *wp.add(1) = b;
                        $out.set_len(base + 2);
                    }
                    return;
                }
                if m == 3 {
                    let t0 = *tok;
                    let t1 = *tok.add(1);
                    let t2 = *tok.add(2);
                    let (r0, r1) = if or_all < DENSE_N {
                        // Launch both 2 MiB dense loads back-to-back before branching.
                        let dp = $map.dense.as_ptr();
                        let d0 = *dp.add(((t0 as usize) << DENSE_BITS) | (t1 as usize));
                        let d1 = *dp.add(((t1 as usize) << DENSE_BITS) | (t2 as usize));
                        ($map.decode_dense(d0, t0, t1), $map.decode_dense(d1, t1, t2))
                    } else {
                        let r0 = if ((*lr & 1) & (*lr.add(1) >> 1)) != 0 {
                            if (t0 | t1) < DENSE_N {
                                $map.lookup_dense(t0, t1)
                            } else {
                                let kh = MergeMap::pack_key(t0, t1);
                                let h = MergeMap::hash_packed(kh);
                                let bk = $map.bucket_of(t0, t1, h);
                                if $map.bloom_may_contain_b(h, bk) { $map.$probe(kh, bk) } else { u32::MAX }
                            }
                        } else {
                            u32::MAX
                        };
                        let r1 = if ((*lr.add(1) & 1) & (*lr.add(2) >> 1)) != 0 {
                            if (t1 | t2) < DENSE_N {
                                $map.lookup_dense(t1, t2)
                            } else {
                                let kh = MergeMap::pack_key(t1, t2);
                                let h = MergeMap::hash_packed(kh);
                                let bk = $map.bucket_of(t1, t2, h);
                                if $map.bloom_may_contain_b(h, bk) { $map.$probe(kh, bk) } else { u32::MAX }
                            }
                        } else {
                            u32::MAX
                        };
                        (r0, r1)
                    };
                    if r0 == u32::MAX && r1 == u32::MAX {
                        $out.reserve(3);
                        let base = $out.len();
                        let wp = $out.as_mut_ptr().add(base);
                        *wp = t0;
                        *wp.add(1) = t1;
                        *wp.add(2) = t2;
                        $out.set_len(base + 3);
                        return;
                    }
                    let (a, b) = if r0 <= r1 {
                        (if fast_target { r0.wrapping_add(lin_off) } else { $map.target(r0) }, t2)
                    } else {
                        (t0, if fast_target { r1.wrapping_add(lin_off) } else { $map.target(r1) })
                    };
                    let r2 = $map.lookup_rank(a, b);
                    if r2 != u32::MAX {
                        $out.push(if fast_target { r2.wrapping_add(lin_off) } else { $map.target(r2) });
                    } else {
                        $out.reserve(2);
                        let base = $out.len();
                        let wp = $out.as_mut_ptr().add(base);
                        *wp = a;
                        *wp.add(1) = b;
                        $out.set_len(base + 2);
                    }
                    return;
                }
                let mr = m - 1;
                for k in 0..mr {
                    let t0 = *tok.add(k);
                    let t1 = *tok.add(k + 1);
                    let r = if (t0 | t1) < DENSE_N {
                        $map.lookup_dense(t0, t1)
                    } else if ((*lr.add(k) & 1) & (*lr.add(k + 1) >> 1)) != 0 {
                        let kh = MergeMap::pack_key(t0, t1);
                        let h = MergeMap::hash_packed(kh);
                        let b = $map.bucket_of(t0, t1, h);
                        if $map.bloom_may_contain_b(h, b) {
                            $map.$probe(kh, b)
                        } else {
                            u32::MAX
                        }
                    } else {
                        u32::MAX
                    };
                    let valid = r != u32::MAX;
                    let p = (r << 6) | (k as u32);
                    *rnk.add(k) = p;
                    active |= (valid as u64) << k;
                    let cand = if valid { p } else { u32::MAX };
                    best = best.min(cand);
                }
                n = m;
            } else if !$map.has_dense_byte_overflow {
                for i in 0..nr {
                    let b = *cp.add(i) as usize;
                    *tok.add(i) = *$singleton.get_unchecked(b);
                    *lr.add(i) = *blr.add(b);
                    let d = (*br.add(i) & 0xFFFF) as u16;
                    if d != DENSE_NONE {
                        let p = ((d as u32) << 6) | (i as u32);
                        *rnk.add(i) = p;
                        active |= 1u64 << i;
                        best = best.min(p);
                    }
                }
                let blast = *cp.add(nr) as usize;
                *tok.add(nr) = *$singleton.get_unchecked(blast);
                *lr.add(nr) = *blr.add(blast);
            } else {
                for i in 0..nr {
                    let b = *cp.add(i) as usize;
                    let t0 = *$singleton.get_unchecked(b);
                    *tok.add(i) = t0;
                    *lr.add(i) = *blr.add(b);
                    let d = (*br.add(i) & 0xFFFF) as u16;
                    let r = if d < DENSE_OVERFLOW {
                        d as u32
                    } else if d == DENSE_NONE {
                        u32::MAX
                    } else {
                        $map.probe_dense_overflow(t0, *$singleton.get_unchecked(*cp.add(i + 1) as usize))
                    };
                    if r != u32::MAX {
                        let p = (r << 6) | (i as u32);
                        *rnk.add(i) = p;
                        active |= 1u64 << i;
                        best = best.min(p);
                    }
                }
                let blast = *cp.add(nr) as usize;
                *tok.add(nr) = *$singleton.get_unchecked(blast);
                *lr.add(nr) = *blr.add(blast);
            }
        } else {
            let mut b0 = *cp as usize;
            if !$map.has_dense_byte_overflow {
                for i in 0..nr {
                    let b1 = *cp.add(i + 1) as usize;
                    *tok.add(i) = *$singleton.get_unchecked(b0);
                    *lr.add(i) = *blr.add(b0);
                    let d = *bp.add((b0 << 8) | b1) as u16;
                    if d != DENSE_NONE {
                        let p = ((d as u32) << 6) | (i as u32);
                        *rnk.add(i) = p;
                        active |= 1u64 << i;
                        best = best.min(p);
                    }
                    b0 = b1;
                }
            } else {
                for i in 0..nr {
                    let b1 = *cp.add(i + 1) as usize;
                    let t0 = *$singleton.get_unchecked(b0);
                    *tok.add(i) = t0;
                    *lr.add(i) = *blr.add(b0);
                    let d = *bp.add((b0 << 8) | b1) as u16;
                    let r = if d < DENSE_OVERFLOW {
                        d as u32
                    } else if d == DENSE_NONE {
                        u32::MAX
                    } else {
                        $map.probe_dense_overflow(t0, *$singleton.get_unchecked(b1))
                    };
                    if r != u32::MAX {
                        let p = (r << 6) | (i as u32);
                        *rnk.add(i) = p;
                        active |= 1u64 << i;
                        best = best.min(p);
                    }
                    b0 = b1;
                }
            }
            *tok.add(nr) = *$singleton.get_unchecked(b0);
            *lr.add(nr) = *blr.add(b0);
        }
        if active == 0 {
            $out.reserve(n);
            let base = $out.len();
            std::ptr::copy_nonoverlapping(tok, $out.as_mut_ptr().add(base), n);
            $out.set_len(base + n);
            return;
        }
        // Sentinels: prev[0] == MAX_SMALL and next[last] == n both map to lr == 0,
        // eliminating both boundary branches from `do_l` and `do_r` in the hot loop.
        *lr.add(n) = 0;
        *lr.add(MAX_SMALL) = 0;
        let mut prev_buf = std::mem::MaybeUninit::<[u8; MAX_SMALL + 1]>::uninit();
        let mut next_buf = std::mem::MaybeUninit::<[u8; MAX_SMALL]>::uninit();
        let prev = prev_buf.as_mut_ptr() as *mut u8;
        let next = next_buf.as_mut_ptr() as *mut u8;
        // Fixed-size SIMD copy (16B handles ~97% of cold chunks in 1 instruction!).
        if n <= 16 {
            std::ptr::copy_nonoverlapping(INIT_PREV.as_ptr(), prev, 16);
            std::ptr::copy_nonoverlapping(INIT_NEXT.as_ptr(), next, 16);
        } else if n <= 32 {
            std::ptr::copy_nonoverlapping(INIT_PREV.as_ptr(), prev, 32);
            std::ptr::copy_nonoverlapping(INIT_NEXT.as_ptr(), next, 32);
        } else {
            std::ptr::copy_nonoverlapping(INIT_PREV.as_ptr(), prev, 64);
            std::ptr::copy_nonoverlapping(INIT_NEXT.as_ptr(), next, 64);
        }
        loop {
            let rank = best >> 6;
            let bi = (best & 63) as usize;
            let (merged, mlr_pre) = if fast_target {
                (rank.wrapping_add(lin_off), 0u8)
            } else {
                let raw = *$map.targets.get_unchecked(rank as usize);
                (raw & TARGET_ID_MASK, (raw >> 30) as u8)
            };
            let r = *next.add(bi) as usize;
            let rr = *next.add(r) as usize;
            *tok.add(bi) = merged;
            *next.add(bi) = rr as u8;
            *prev.add(rr) = bi as u8;
            // Single 99.99%-not-taken check (avoids 25%-mispredicted `bi == 0` branch).
            if (bi | (rr ^ n)) == 0 {
                break;
            }
            let l = *prev.add(bi) as usize;
            // When bi == 0, prev[0] == MAX_SMALL == 64; wrapping_shl(64) == 1 << 0 == 1 << bi,
            // which is already cleared (becomes 3 parallel BMI2 `shlx` with zero cmove).
            active &= !((1u64 << r) | (1u64 << bi) | 1u64.wrapping_shl(l as u32));
            let mlr = if fast_target {
                $map.lr_bits_unchecked(merged)
            } else {
                mlr_pre
            };
            *lr.add(bi) = mlr;
            let (rl, rr_val) = if mlr != 0 {
                // Sentinel lr[MAX_SMALL] == 0 (when bi == 0) and lr[n] == 0 (when rr == n).
                let do_l = ((mlr >> 1) & *lr.add(l) & 1) != 0;
                let do_r = (mlr & (*lr.add(rr) >> 1) & 1) != 0;
                if do_l && do_r {
                    let tl = *tok.add(l);
                    let tr = *tok.add(rr);
                    if (merged | tl | tr) < DENSE_N {
                        // Launch both 2 MiB dense loads back-to-back BEFORE decoding
                        // so both L2/L3 fetches issue in the same cycle!
                        let dp = $map.dense.as_ptr();
                        let dl = *dp.add(((tl as usize) << DENSE_BITS) | (merged as usize));
                        let dr = *dp.add(((merged as usize) << DENSE_BITS) | (tr as usize));
                        ($map.decode_dense(dl, tl, merged), $map.decode_dense(dr, merged, tr))
                    } else if (tl | merged) < DENSE_N {
                        let kh_r = MergeMap::pack_key(merged, tr);
                        let hr = MergeMap::hash_packed(kh_r);
                        let b_r = $map.bucket_of(merged, tr, hr);
                        // Issue `bloom[b_r]` load concurrently with `dense[tl, merged]` load!
                        let wr = *$map.bloom.get_unchecked(b_r);
                        let dl = *$map.dense.get_unchecked(((tl as usize) << DENSE_BITS) | (merged as usize));
                        let rl = $map.decode_dense(dl, tl, merged);
                        let rr_v = if MergeMap::bloom_hit(wr, hr) {
                            $map.$probe(kh_r, b_r)
                        } else {
                            u32::MAX
                        };
                        (rl, rr_v)
                    } else if (merged | tr) < DENSE_N {
                        let kh_l = MergeMap::pack_key(tl, merged);
                        let hl = MergeMap::hash_packed(kh_l);
                        let b_l = $map.bucket_of(tl, merged, hl);
                        // Issue `bloom[b_l]` load concurrently with `dense[merged, tr]` load!
                        let wl = *$map.bloom.get_unchecked(b_l);
                        let dr = *$map.dense.get_unchecked(((merged as usize) << DENSE_BITS) | (tr as usize));
                        let rr_v = $map.decode_dense(dr, merged, tr);
                        let rl = if MergeMap::bloom_hit(wl, hl) {
                            $map.$probe(kh_l, b_l)
                        } else {
                            u32::MAX
                        };
                        (rl, rr_v)
                    } else {
                        let kh_l = MergeMap::pack_key(tl, merged);
                        let kh_r = MergeMap::pack_key(merged, tr);
                        let hl = MergeMap::hash_packed(kh_l);
                        let hr = MergeMap::hash_packed(kh_r);
                        let b_l = $map.bucket_of(tl, merged, hl);
                        let b_r = $map.bucket_of(merged, tr, hr);
                        let bp = $map.bloom.as_ptr();
                        let wl = *bp.add(b_l);
                        let wr = *bp.add(b_r);
                        let ok_l = MergeMap::bloom_hit(wl, hl);
                        let ok_r = MergeMap::bloom_hit(wr, hr);
                        if ok_l && ok_r {
                            $map.prefetch_bucket_packed(b_r);
                            ($map.$probe(kh_l, b_l), $map.$probe(kh_r, b_r))
                        } else {
                            (
                                if ok_l { $map.$probe(kh_l, b_l) } else { u32::MAX },
                                if ok_r { $map.$probe(kh_r, b_r) } else { u32::MAX },
                            )
                        }
                    }
                } else if do_l {
                    let tl = *tok.add(l);
                    let rl = if (tl | merged) < DENSE_N {
                        $map.lookup_dense(tl, merged)
                    } else {
                        let kh_l = MergeMap::pack_key(tl, merged);
                        let hl = MergeMap::hash_packed(kh_l);
                        let b_l = $map.bucket_of(tl, merged, hl);
                        if $map.bloom_may_contain_b(hl, b_l) {
                            $map.$probe(kh_l, b_l)
                        } else {
                            u32::MAX
                        }
                    };
                    (rl, u32::MAX)
                } else if do_r {
                    let tr = *tok.add(rr);
                    let rr_v = if (merged | tr) < DENSE_N {
                        $map.lookup_dense(merged, tr)
                    } else {
                        let kh_r = MergeMap::pack_key(merged, tr);
                        let hr = MergeMap::hash_packed(kh_r);
                        let b_r = $map.bucket_of(merged, tr, hr);
                        if $map.bloom_may_contain_b(hr, b_r) {
                            $map.$probe(kh_r, b_r)
                        } else {
                            u32::MAX
                        }
                    };
                    (u32::MAX, rr_v)
                } else {
                    (u32::MAX, u32::MAX)
                }
            } else {
                (u32::MAX, u32::MAX)
            };
            // OOO latency-hiding: reduce untouched `active` BEFORE storing the
            // newly probed `rnk[l]`/`rnk[bi]`. Zero data dependency on `(rl, rr_val)`
            // lets the OOO core hide the min-scan behind L2/L3 dense/bloom/bucket
            // loads, eliminates STLF stalls, and scans 1-2 fewer active bits!
            let mut m = active;
            best = if m != 0 {
                let i0 = m.trailing_zeros() as usize;
                m &= m - 1;
                let mut b0 = *rnk.add(i0);
                if m != 0 {
                    let i1 = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let mut b1 = *rnk.add(i1);
                    while m != 0 {
                        let ia = m.trailing_zeros() as usize;
                        m &= m - 1;
                        b0 = b0.min(*rnk.add(ia));
                        if m == 0 {
                            break;
                        }
                        let ib = m.trailing_zeros() as usize;
                        m &= m - 1;
                        b1 = b1.min(*rnk.add(ib));
                    }
                    b0.min(b1)
                } else {
                    b0
                }
            } else {
                u32::MAX
            };
            if rl != u32::MAX {
                let p = (rl << 6) | (l as u32);
                *rnk.add(l) = p;
                active |= 1u64 << l;
                best = best.min(p);
            }
            if rr_val != u32::MAX {
                let p = (rr_val << 6) | (bi as u32);
                *rnk.add(bi) = p;
                active |= 1u64 << bi;
                best = best.min(p);
            }
            if active == 0 {
                break;
            }
        }
        $out.reserve(n);
        let base = $out.len();
        let mut wp = $out.as_mut_ptr().add(base);
        let mut cur = 0usize;
        while cur < n {
            *wp = *tok.add(cur);
            wp = wp.add(1);
            cur = *next.add(cur) as usize;
        }
        $out.set_len(wp.offset_from($out.as_ptr()) as usize);
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,bmi1,bmi2")]
unsafe fn merge_bytes_ll_avx512(chunk: &[u8], singleton: &[u32; 256], map: &MergeMap, out: &mut Vec<u32>) {
    merge_bytes_ll_body!(chunk, singleton, map, out, probe_bucket_avx512)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn merge_bytes_ll_avx2(chunk: &[u8], singleton: &[u32; 256], map: &MergeMap, out: &mut Vec<u32>) {
    merge_bytes_ll_body!(chunk, singleton, map, out, probe_bucket_avx2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1")]
unsafe fn merge_bytes_ll_bmi1(chunk: &[u8], singleton: &[u32; 256], map: &MergeMap, out: &mut Vec<u32>) {
    merge_bytes_ll_body!(chunk, singleton, map, out, probe_bucket_scalar)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn merge_bytes_ll_default(chunk: &[u8], singleton: &[u32; 256], map: &MergeMap, out: &mut Vec<u32>) {
    merge_bytes_ll_body!(chunk, singleton, map, out, probe_bucket_neon)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn merge_bytes_ll_default(chunk: &[u8], singleton: &[u32; 256], map: &MergeMap, out: &mut Vec<u32>) {
    merge_bytes_ll_body!(chunk, singleton, map, out, probe_bucket_scalar)
}

/// Fast zero-copy canonical BPE for `1 <= chunk.len() <= 64` when
/// `map.init_byte_tables` succeeded. Appends merged tokens directly to `out`.
#[inline]
pub fn merge_bytes_into(chunk: &[u8], singleton: &[u32; 256], map: &MergeMap, out: &mut Vec<u32>) {
    #[cfg(target_arch = "x86_64")]
    {
        match bpe_x86_tier() {
            3 => {
                unsafe { merge_bytes_ll_avx512(chunk, singleton, map, out) };
                return;
            }
            2 => {
                unsafe { merge_bytes_ll_avx2(chunk, singleton, map, out) };
                return;
            }
            1 => {
                unsafe { merge_bytes_ll_bmi1(chunk, singleton, map, out) };
                return;
            }
            _ => {}
        }
    }
    unsafe { merge_bytes_ll_default(chunk, singleton, map, out) };
}


#[must_use]
pub fn merge(
    tokens: &mut Vec<u32>,
    map: &MergeMap,
    ranks: &mut Vec<u32>,
    ntok: &mut Vec<u32>,
    src: &mut Vec<i32>,
    nrank: &mut Vec<u32>,
) -> bool {
    let mut n = tokens.len();
    if n <= 1 {
        return true;
    }
    if n <= MAX_SMALL && !map.buckets.is_empty() {
        // Exact canonical stack linked-list + SIMD min merge — faster AND
        // canonical even on rank-inverted vocabularies (never needs to bail!).
        merge_small_canonical(tokens, map);
        return true;
    }
    ranks.clear();
    let mut min = u32::MAX;
    for i in 0..n - 1 {
        let (a, b) = unsafe { (*tokens.get_unchecked(i), *tokens.get_unchecked(i + 1)) };
        let r = map.lookup_rank(a, b);
        ranks.push(r);
        if r < min {
            min = r;
        }
    }

    while min != u32::MAX {
        let applied = min;
        let target = map.target(min);
        ntok.clear();
        src.clear();
        let mut i = 0usize;
        // Apply every pair whose rank == min, left to right (non-overlapping).
        unsafe {
            while i < n {
                if i + 1 < n && *ranks.get_unchecked(i) == min {
                    ntok.push(target);
                    src.push(-1); // freshly merged token
                    i += 2;
                } else {
                    ntok.push(*tokens.get_unchecked(i));
                    src.push(i as i32);
                    i += 1;
                }
            }
        }
        std::mem::swap(tokens, ntok);
        n = tokens.len();

        // Rebuild pair ranks: reuse the cached rank when both tokens are
        // unchanged copies that were adjacent before; otherwise look up.
        nrank.clear();
        min = u32::MAX;
        if n > 1 {
            for k in 0..n - 1 {
                let (sa, sb) = unsafe { (*src.get_unchecked(k), *src.get_unchecked(k + 1)) };
                let r = if sa >= 0 && sb == sa + 1 {
                    unsafe { *ranks.get_unchecked(sa as usize) }
                } else {
                    let (a, b) =
                        unsafe { (*tokens.get_unchecked(k), *tokens.get_unchecked(k + 1)) };
                    map.lookup_rank(a, b)
                };
                nrank.push(r);
                if r < min {
                    min = r;
                }
            }
        }
        std::mem::swap(ranks, nrank);
        // Rank inversion: a freshly created pair undercut the rank we just applied,
        // so the batch result is not canonical. Bail; the caller redoes canonically.
        if min < applied {
            return false;
        }
    }
    true
}

/// Reusable scratch for `merge_canonical` (doubly-linked list + packed-u64
/// min-heap with cached pair ranks for zero-lookup pop validation), so the
/// canonical path allocates nothing per chunk.
#[derive(Default)]
pub struct CanonScratch {
    prev: Vec<u32>,
    next: Vec<u32>,
    rnk: Vec<u32>,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<u64>>,
    out: Vec<u32>,
    bq: RankQueue,
}

/// Bucket queue keyed by merge rank for very long pieces: per-rank singly
/// linked lists of positions plus a 3-level occupancy bitmap (find-min = three
/// `tzcnt`s). Every list is emptied before `merge_canonical_long` returns, so
/// the rank-indexed arrays are reused across calls without clearing.
#[derive(Default)]
struct RankQueue {
    head: Vec<u32>,
    l0: Vec<u64>,
    l1: Vec<u64>,
    l2: Vec<u64>,
    node_pos: Vec<u32>,
    node_next: Vec<u32>,
    batch: Vec<u32>,
}

const BQ_NONE: u32 = u32::MAX;

impl RankQueue {
    fn ensure(&mut self, r: u32) {
        let need = r as usize + 1;
        if need > self.head.len() {
            // grow in 4096-rank steps (at least 1.5x): sized by the ranks seen,
            // not rounded up to a power of two (~1 MB for a 250k-merge vocab)
            let n = need.max(self.head.len() * 3 / 2).next_multiple_of(4096);
            self.head.resize(n, BQ_NONE);
            self.l0.resize(n.div_ceil(64), 0);
            self.l1.resize(n.div_ceil(64 * 64), 0);
            self.l2.resize(n.div_ceil(64 * 64 * 64), 0);
        }
    }

    #[inline(always)]
    fn push(&mut self, r: u32, pos: u32) {
        if r as usize >= self.head.len() {
            self.ensure(r);
        }
        let ru = r as usize;
        let node = self.node_pos.len() as u32;
        self.node_pos.push(pos);
        // SAFETY: ru < head.len() (ensured above); bitmap lengths follow head.
        unsafe {
            self.node_next.push(*self.head.get_unchecked(ru));
            *self.head.get_unchecked_mut(ru) = node;
            *self.l0.get_unchecked_mut(ru >> 6) |= 1u64 << (ru & 63);
            *self.l1.get_unchecked_mut(ru >> 12) |= 1u64 << ((ru >> 6) & 63);
            *self.l2.get_unchecked_mut(ru >> 18) |= 1u64 << ((ru >> 12) & 63);
        }
    }

    /// Lowest non-empty rank, or None.
    #[inline(always)]
    fn min(&self) -> Option<u32> {
        let w2 = self.l2.iter().position(|&w| w != 0)?;
        let i1 = (w2 << 6) | self.l2[w2].trailing_zeros() as usize;
        let i0 = (i1 << 6) | self.l1[i1].trailing_zeros() as usize;
        Some(((i0 << 6) | self.l0[i0].trailing_zeros() as usize) as u32)
    }

    /// Empty every bucket (the per-rank lists are reused across calls).
    fn clear_all(&mut self) {
        while let Some(r) = self.min() {
            let ru = r as usize;
            self.head[ru] = BQ_NONE;
            self.l0[ru >> 6] = 0;
            self.l1[ru >> 12] &= !(1u64 << ((ru >> 6) & 63));
            if self.l1[ru >> 12] == 0 {
                self.l2[ru >> 18] &= !(1u64 << ((ru >> 12) & 63));
            }
            // l0 word cleared whole: reset the other heads it covered too
            let base = ru & !63;
            let end = (base + 64).min(self.head.len());
            for h in &mut self.head[base..end] {
                *h = BQ_NONE;
            }
        }
    }

    /// Move rank `r`'s positions into `batch` (ascending) and empty its bucket.
    fn take_sorted(&mut self, r: u32) {
        let ru = r as usize;
        self.batch.clear();
        let mut nd = self.head[ru];
        while nd != BQ_NONE {
            self.batch.push(self.node_pos[nd as usize]);
            nd = self.node_next[nd as usize];
        }
        self.head[ru] = BQ_NONE;
        self.l0[ru >> 6] &= !(1u64 << (ru & 63));
        if self.l0[ru >> 6] == 0 {
            self.l1[ru >> 12] &= !(1u64 << ((ru >> 6) & 63));
            if self.l1[ru >> 12] == 0 {
                self.l2[ru >> 18] &= !(1u64 << ((ru >> 12) & 63));
            }
        }
        if self.batch.len() > 1 {
            self.batch.sort_unstable();
        }
    }
}

/// Pieces at least this many symbols long use the rank bucket queue instead of
/// the binary heap. Measured faster from ~65 symbols up (1.2x at 100 bytes,
/// 3-4x at 1 MB, where every heap push / pop misses cache).
pub const LONG_CANON_MIN: usize = 65;

/// `merge_canonical` for very long pieces, same result: merges in strictly
/// increasing (rank, position) order. All positions of the current lowest rank
/// are taken at once and applied left to right. A merge never creates a pair of
/// its own rank (the new token's bytes are longer than either part), and on a
/// rank-inverted table a merge that creates a LOWER-ranked pair stops the batch
/// and returns the rest to the queue, so the global order is exactly the heap's.
/// Positions handed back are capped at n in total, after which the heap finishes
/// the piece, so the worst case stays O(n log n).
fn merge_canonical_long(tokens: &mut Vec<u32>, map: &MergeMap, s: &mut CanonScratch) {
    let n = tokens.len();
    let none = n as u32;
    s.prev.clear();
    s.next.clear();
    s.rnk.clear();
    s.prev.reserve(n);
    s.next.reserve(n);
    s.rnk.reserve(n);
    for i in 0..n {
        s.prev.push(if i == 0 { none } else { (i - 1) as u32 });
        s.next.push((i + 1) as u32);
    }
    let q = &mut s.bq;
    q.node_pos.clear();
    q.node_next.clear();
    // push in descending position so each bucket list comes out nearly ascending
    s.rnk.resize(n, u32::MAX);
    for i in (0..n - 1).rev() {
        let r = unsafe { map.lookup_rank(*tokens.get_unchecked(i), *tokens.get_unchecked(i + 1)) };
        s.rnk[i] = r;
        if r != u32::MAX {
            q.push(r, i as u32);
        }
    }
    let mut batch = std::mem::take(&mut q.batch);
    let mut requeued = 0usize;
    while let Some(r) = q.min() {
        q.batch = std::mem::take(&mut batch);
        q.take_sorted(r);
        batch = std::mem::take(&mut q.batch);
        let mut bi = 0usize;
        while bi < batch.len() {
            let i = batch[bi] as usize;
            bi += 1;
            if unsafe { *s.rnk.get_unchecked(i) } != r {
                continue;
            }
            let j = unsafe { *s.next.get_unchecked(i) } as usize;
            let t = map.target(r);
            let mut lower = false;
            unsafe {
                *tokens.get_unchecked_mut(i) = t;
                *s.rnk.get_unchecked_mut(j) = u32::MAX;
                let k = *s.next.get_unchecked(j);
                *s.next.get_unchecked_mut(i) = k;
                if k != none {
                    *s.prev.get_unchecked_mut(k as usize) = i as u32;
                }
                let p = *s.prev.get_unchecked(i);
                if p != none {
                    let pu = p as usize;
                    let pr = map.lookup_rank(*tokens.get_unchecked(pu), t);
                    *s.rnk.get_unchecked_mut(pu) = pr;
                    if pr != u32::MAX {
                        q.push(pr, p);
                        lower |= pr < r;
                    }
                }
                if k != none {
                    let nr = map.lookup_rank(t, *tokens.get_unchecked(k as usize));
                    *s.rnk.get_unchecked_mut(i) = nr;
                    if nr != u32::MAX {
                        q.push(nr, i as u32);
                        lower |= nr < r;
                    }
                } else {
                    *s.rnk.get_unchecked_mut(i) = u32::MAX;
                }
            }
            if lower {
                // a lower rank must run first: hand the rest of this rank back.
                // Rank-inverted tables can make this happen at every merge of a
                // long periodic piece (quadratic), so past a linear budget the
                // rest of the piece finishes on the heap from the current state.
                requeued += batch.len() - bi;
                if requeued > n {
                    q.batch = batch;
                    q.clear_all();
                    s.heap.clear();
                    let mut i = 0u32;
                    while i != none {
                        let ri = unsafe { *s.rnk.get_unchecked(i as usize) };
                        if ri != u32::MAX {
                            s.heap.push(std::cmp::Reverse(((ri as u64) << 32) | (i as u64)));
                        }
                        i = unsafe { *s.next.get_unchecked(i as usize) };
                    }
                    heap_run(tokens, map, s, none);
                    return;
                }
                for &pos in &batch[bi..] {
                    q.push(r, pos);
                }
                break;
            }
        }
    }
    q.batch = batch;
    s.out.clear();
    let mut i = 0u32;
    loop {
        s.out.push(unsafe { *tokens.get_unchecked(i as usize) });
        let nx = unsafe { *s.next.get_unchecked(i as usize) };
        if nx == none {
            break;
        }
        i = nx;
    }
    std::mem::swap(tokens, &mut s.out);
}

/// Canonical BPE (exact HF/tiktoken semantics): repeatedly merge the single
/// adjacent pair of globally-lowest rank, leftmost on ties. Doubly-linked list +
/// binary heap with cached pair ranks => O(n log n) with ZERO hash lookups on
/// heap pops (at most 2 lookups per actual merge), exact for ANY merge table
/// (monotonic or rank-inverted) and 20-100x faster than `StreamTables` on long
/// chunks (> 64 bytes) because it never walks `next_token1_dest` chains.
pub fn merge_canonical(tokens: &mut Vec<u32>, map: &MergeMap, s: &mut CanonScratch) {
    let n = tokens.len();
    if n <= 1 {
        return;
    }
    if n <= MAX_SMALL && !map.buckets.is_empty() {
        merge_small_canonical(tokens, map);
        return;
    }
    if n >= LONG_CANON_MIN {
        merge_canonical_long(tokens, map, s);
        return;
    }
    merge_canonical_heap(tokens, map, s);
}

/// The binary-heap form of `merge_canonical` (any length; reference for tests).
pub fn merge_canonical_heap(tokens: &mut Vec<u32>, map: &MergeMap, s: &mut CanonScratch) {
    use std::cmp::Reverse;
    let n = tokens.len();
    if n <= 1 {
        return;
    }
    let none = n as u32; // sentinel for "no neighbour"
    s.prev.clear();
    s.next.clear();
    s.rnk.clear();
    s.heap.clear();
    s.prev.reserve(n);
    s.next.reserve(n);
    s.rnk.reserve(n);
    let mut or_all = 0u32;
    for i in 0..n {
        or_all |= unsafe { *tokens.get_unchecked(i) };
        s.prev.push(if i == 0 { none } else { (i - 1) as u32 });
        s.next.push((i + 1) as u32); // next[n - 1] == n == none
    }
    // Initial adjacent-pair ranks: direct L2 dense table when all tokens < DENSE_N (unremapped).
    if !map.use_dense_remap && or_all < DENSE_N {
        let dense = map.dense.as_ptr();
        for i in 0..n - 1 {
            let a = unsafe { *tokens.get_unchecked(i) };
            let b = unsafe { *tokens.get_unchecked(i + 1) };
            let d = unsafe { *dense.add(((a as usize) << DENSE_BITS) | (b as usize)) };
            let r = if d < DENSE_OVERFLOW {
                d as u32
            } else if d == DENSE_NONE {
                u32::MAX
            } else {
                map.probe_dense_overflow(a, b)
            };
            s.rnk.push(r);
            if r != u32::MAX {
                s.heap.push(Reverse(((r as u64) << 32) | (i as u64)));
            }
        }
    } else {
        for i in 0..n - 1 {
            let r = unsafe { map.lookup_rank(*tokens.get_unchecked(i), *tokens.get_unchecked(i + 1)) };
            s.rnk.push(r);
            if r != u32::MAX {
                s.heap.push(Reverse(((r as u64) << 32) | (i as u64)));
            }
        }
    }
    s.rnk.push(u32::MAX);
    heap_run(tokens, map, s, none);
}

/// Heap phase of canonical BPE over the linked list in `s` (prev / next / rnk
/// current, `s.heap` holding every live pair), then gather the survivors.
fn heap_run(tokens: &mut Vec<u32>, map: &MergeMap, s: &mut CanonScratch, none: u32) {
    use std::cmp::Reverse;
    // Pop lowest (rank, position). `rnk[i]` always equals the exact current
    // pair rank of `(tokens[i], tokens[next[i]])` (or `u32::MAX` if dead/tail),
    // validating pops with zero hash probes.
    while let Some(Reverse(packed)) = s.heap.pop() {
        let r = (packed >> 32) as u32;
        let i = packed as u32 as usize;
        if unsafe { *s.rnk.get_unchecked(i) } != r {
            continue;
        }
        let j = unsafe { *s.next.get_unchecked(i) } as usize;
        let t = map.target(r);
        unsafe {
            *tokens.get_unchecked_mut(i) = t;
            *s.rnk.get_unchecked_mut(j) = u32::MAX; // j folded into i (dead)
            let k = *s.next.get_unchecked(j);
            *s.next.get_unchecked_mut(i) = k;
            if k != none {
                *s.prev.get_unchecked_mut(k as usize) = i as u32;
            }
            let p = *s.prev.get_unchecked(i);
            if p != none {
                let pu = p as usize;
                let pr = map.lookup_rank(*tokens.get_unchecked(pu), t);
                *s.rnk.get_unchecked_mut(pu) = pr;
                if pr != u32::MAX {
                    s.heap.push(Reverse(((pr as u64) << 32) | (p as u64)));
                }
            }
            if k != none {
                let nr = map.lookup_rank(t, *tokens.get_unchecked(k as usize));
                *s.rnk.get_unchecked_mut(i) = nr;
                if nr != u32::MAX {
                    s.heap.push(Reverse(((nr as u64) << 32) | (i as u64)));
                }
            } else {
                *s.rnk.get_unchecked_mut(i) = u32::MAX;
            }
        }
    }
    // Gather survivors by walking the list from head 0 (never folded away).
    s.out.clear();
    let mut i = 0u32;
    loop {
        s.out.push(unsafe { *tokens.get_unchecked(i as usize) });
        let nx = unsafe { *s.next.get_unchecked(i as usize) };
        if nx == none {
            break;
        }
        i = nx;
    }
    std::mem::swap(tokens, &mut s.out);
}

/// Like `merge`, but carries a parallel `spans` array so each output token keeps
/// the byte range it came from. Same apply-all-lowest-rank result as `merge`
/// (verified by encode_with_offsets's ids matching encode_ordinary). Not the hot
/// path (only `encode_with_offsets` uses it), so kept simple.
pub fn merge_with_spans(
    tokens: &mut Vec<u32>,
    spans: &mut Vec<(usize, usize)>,
    map: &MergeMap,
    pairs: &mut Vec<(u32, u32)>,
) {
    let mut n = tokens.len();
    if n <= 1 {
        return;
    }
    loop {
        pairs.clear();
        let mut best = u32::MAX;
        for i in 0..n - 1 {
            let (r, t) = map.lookup(tokens[i], tokens[i + 1]);
            pairs.push((r, t));
            if r < best {
                best = r;
            }
        }
        if best == u32::MAX {
            break;
        }
        let mut w = 0usize;
        let mut i = 0usize;
        while i < n {
            if i + 1 < n && pairs[i].0 == best {
                tokens[w] = pairs[i].1;
                spans[w] = (spans[i].0, spans[i + 1].1);
                w += 1;
                i += 2;
            } else {
                tokens[w] = tokens[i];
                spans[w] = spans[i];
                w += 1;
                i += 1;
            }
        }
        tokens.truncate(w);
        spans.truncate(w);
        n = w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// Is a merge table monotonic (every token produced before consumed)? Mirrors
    /// the runtime flag; on monotonic tables the batch/streaming mergers are canonical.
    fn is_monotonic(merges: &[(u32, u32, u32)], vocab_size: usize) -> bool {
        let mut produce_max = vec![-1i64; vocab_size];
        let mut consume_min = vec![i64::MAX; vocab_size];
        for (i, &(a, b, t)) in merges.iter().enumerate() {
            let i = i as i64;
            produce_max[t as usize] = produce_max[t as usize].max(i);
            consume_min[a as usize] = consume_min[a as usize].min(i);
            consume_min[b as usize] = consume_min[b as usize].min(i);
        }
        (0..vocab_size).all(|t| produce_max[t] < 0 || consume_min[t] > produce_max[t])
    }

    /// Every engine must agree with brute-force canonical BPE: `merge_canonical`
    /// always; the batch `merge` whenever it reports success (no bail); and the
    /// streaming merger on monotonic tables. (Random tables exercise both monotonic
    /// and rank-inverted shapes, so this also covers the bail/redo path.)
    #[test]
    fn engines_match_canonical() {
        let mut seed = 0x1234_5678u64;
        for _round in 0..500 {
            let base = 8u32 + (lcg(&mut seed) % 56) as u32;
            let nmerges = 20 + (lcg(&mut seed) % 300) as u32;
            let mut merges: Vec<(u32, u32, u32)> = Vec::new();
            let mut seen: HashSet<(u32, u32)> = HashSet::new();
            let mut next_id = base;
            for _ in 0..nmerges {
                let t1 = (lcg(&mut seed) as u32) % next_id;
                let t2 = (lcg(&mut seed) as u32) % next_id;
                if seen.insert((t1, t2)) {
                    merges.push((t1, t2, next_id));
                    next_id += 1;
                }
            }
            let vocab_size = next_id as usize;
            let mut map = MergeMap::new(&merges);
            let mut sing_i32 = [0i32; 256];
            let mut sing_u32 = [0u32; 256];
            for b in 0..256 {
                let id = (b as u32) % base;
                sing_i32[b] = id as i32;
                sing_u32[b] = id;
            }
            let st = StreamTables::new(&merges, vocab_size);
            let mono = is_monotonic(&merges, vocab_size);
            let byte_ok = map.init_byte_tables(&sing_i32, &merges, mono);

            for _ in 0..20 {
                let len = (lcg(&mut seed) % 400) as usize;
                let seq: Vec<u32> = (0..len).map(|_| (lcg(&mut seed) as u32) % base).collect();
                let want = canonical(&seq, &merges);
                if byte_ok && len >= 1 && len <= 64 {
                    let bytes: Vec<u8> = seq.iter().map(|&t| t as u8).collect();
                    let mut bout = Vec::new();
                    merge_bytes_into(&bytes, &sing_u32, &map, &mut bout);
                    assert_eq!(bout, want, "merge_bytes_into differs\nseq={:?}", seq);
                }

                // batch merge: result is canonical iff it reports success
                let mut a = seq.clone();
                let (mut r1, mut nt, mut sr, mut r2) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let ok = merge(&mut a, &map, &mut r1, &mut nt, &mut sr, &mut r2);
                if ok {
                    assert_eq!(a, want, "batch claimed canonical but differs\nseq={:?}", seq);
                } else {
                    assert!(!mono, "monotonic table must never bail\nmerges={:?}", merges);
                }

                // canonical merger: always exact
                let mut c = seq.clone();
                let mut cs = CanonScratch::default();
                merge_canonical(&mut c, &map, &mut cs);
                assert_eq!(c, want, "merge_canonical differs\nseq={:?}", seq);

                // streaming merger: canonical on monotonic tables
                if mono {
                    let mut b = Vec::new();
                    let (mut state, mut todo) = (Vec::new(), Vec::new());
                    st.merge_into(&seq, &mut b, &mut state, &mut todo);
                    assert_eq!(b, want, "streaming != canonical on monotonic table\nseq={:?}", seq);
                }
            }
        }
    }

    /// Brute-force canonical BPE (HF/tiktoken semantics): repeatedly merge the
    /// single adjacent pair of globally-lowest rank (leftmost on ties), re-evaluate.
    fn canonical(seq: &[u32], merges: &[(u32, u32, u32)]) -> Vec<u32> {
        canonical_ranked(seq, &rank_map(merges))
    }

    fn rank_map(merges: &[(u32, u32, u32)]) -> std::collections::HashMap<(u32, u32), (u32, u32)> {
        merges.iter().enumerate().map(|(i, &(a, b, t))| ((a, b), (i as u32, t))).collect()
    }

    fn canonical_ranked(seq: &[u32], rank: &std::collections::HashMap<(u32, u32), (u32, u32)>) -> Vec<u32> {
        let mut v = seq.to_vec();
        loop {
            let mut best = u32::MAX;
            let mut bi = usize::MAX;
            for i in 0..v.len().saturating_sub(1) {
                if let Some(&(r, _)) = rank.get(&(v[i], v[i + 1])) {
                    if r < best { best = r; bi = i; }
                }
            }
            if bi == usize::MAX { break; }
            let t = rank[&(v[bi], v[bi + 1])].1;
            v[bi] = t;
            v.remove(bi + 1);
        }
        v
    }

    /// Rank-INVERTED run-length table (the gemma-whitespace shape): token `k`
    /// represents a run of length k+1; for each target length L, the merge
    /// `(L-1)+(1) -> L` is given a LOWER rank for LARGER L (extending a long run is
    /// top priority). Canonical BPE grows one token to MAX then repeats; the
    /// `merge_canonical` must match canonical on the gemma-whitespace shape, and the
    /// batch `merge` must BAIL (report non-canonical) there rather than return a wrong
    /// answer — the contract finish_chunk relies on to redo the chunk canonically.
    #[test]
    fn rank_inverted_canonical_and_bail() {
        const MAX: u32 = 31; // longest run token (ids 0..=MAX-1 => runs 1..=MAX)
        let vocab_size = MAX as usize;
        // merges: (run a)+(run b) -> run (a+b), for all a+b<=MAX. Rank so that the
        // pure "extend by one" (a=L-1,b=1) for large L is lowest. Use rank key =
        // (MAX - (a+b)) primary, then a, to make extension dominate.
        let mut tmp: Vec<((u32, u32), u32)> = Vec::new(); // ((idA,idB), targetId)
        for la in 1..MAX {
            for lb in 1..MAX {
                let l = la + lb;
                if l <= MAX {
                    tmp.push(((la - 1, lb - 1), l - 1));
                }
            }
        }
        // sort: larger total length first (lower rank), then larger la first
        tmp.sort_by_key(|&((a, _), t)| ((MAX - (t + 1)) as u64) << 20 | (MAX - 1 - a) as u64);
        let merges: Vec<(u32, u32, u32)> =
            tmp.iter().map(|&((a, b), t)| (a, b, t)).collect();
        let map = MergeMap::new(&merges);
        assert!(!is_monotonic(&merges, vocab_size), "table should be rank-inverted");

        let mut any_bail = false;
        for n in [2usize, 5, 33, 50, 62, 100, 200] {
            let seq = vec![0u32; n]; // n single-unit tokens
            let want = canonical(&seq, &merges);

            // batch merge must NOT silently return a non-canonical answer
            let mut a = seq.clone();
            let (mut r1, mut nt, mut sr, mut r2) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let ok = merge(&mut a, &map, &mut r1, &mut nt, &mut sr, &mut r2);
            if ok {
                assert_eq!(a, want, "batch claimed canonical but differs (n={n})");
            } else {
                any_bail = true;
            }

            // the canonical fallback must be exact (grows one token to MAX, repeats)
            let mut c = seq.clone();
            let mut cs = CanonScratch::default();
            merge_canonical(&mut c, &map, &mut cs);
            assert_eq!(c, want, "merge_canonical wrong on rank-inverted run (n={n})");
        }
        assert!(any_bail, "batch merge should bail on the rank-inverted runs");
    }

    /// (0,0) must not alias (0,1) in the merge map.
    #[test]
    fn merge_key_no_collision() {
        let merges = vec![(0u32, 0u32, 2u32), (0, 1, 3)];
        let map = MergeMap::new(&merges);
        assert_eq!(map.lookup(0, 0), (0, 2));
        assert_eq!(map.lookup(0, 1), (1, 3));
        assert_eq!(map.lookup(1, 0).0, u32::MAX); // absent
    }

    /// Fuzz 2D-shielded atomic byte-pair pre-collapse across 256-byte monotonic
    /// vocabularies (both identity and permuted singletons, including repeated
    /// byte runs that exercise tie-breaking and edge boundaries).
    #[test]
    fn shield_2d_exact_fuzz() {
        let mut seed = 0x5EED_2D5Cu64;
        for trial in 0..40 {
            let mut sing_i32 = [0i32; 256];
            let mut sing_u32 = [0u32; 256];
            for b in 0..256 {
                let id = if trial % 2 == 0 { b as u32 } else { (b ^ 0x5A) as u32 };
                sing_i32[b] = id as i32;
                sing_u32[b] = id;
            }
            let nmerges = 300 + (lcg(&mut seed) as usize % 800);
            let mut merges = Vec::with_capacity(nmerges);
            let mut seen: HashSet<(u32, u32)> = HashSet::new();
            let mut next_id = 256u32;
            // Bias toward low byte IDs (0..16) so every random chunk triggers heavy
            // multi-level merging, ties, and left/right shield interactions.
            for _ in 0..nmerges {
                let pick = |s: &mut u64, nid: u32| -> u32 {
                    if (lcg(s) & 3) != 0 {
                        (lcg(s) as u32) % 16
                    } else {
                        256 + ((lcg(s) as u32) % (nid - 256).max(1))
                    }
                };
                let t1 = pick(&mut seed, next_id).min(next_id - 1);
                let t2 = pick(&mut seed, next_id).min(next_id - 1);
                if seen.insert((t1, t2)) {
                    merges.push((t1, t2, next_id));
                    next_id += 1;
                }
            }
            let vocab_size = next_id as usize;
            let mut map = MergeMap::new(&merges);
            assert!(is_monotonic(&merges, vocab_size));
            assert!(map.init_byte_tables(&sing_i32, &merges, true));
            assert!(map.has_byte_shield, "2D shield should activate on distinct monotonic 256B vocab");

            for len in [1usize, 2, 3, 4, 5, 6, 7, 8, 12, 16, 23, 32, 64] {
                for _ in 0..10 {
                    let bytes: Vec<u8> = (0..len).map(|_| (lcg(&mut seed) as u8) % 16).collect();
                    let seq: Vec<u32> = bytes.iter().map(|&b| sing_u32[b as usize]).collect();
                    let want = canonical(&seq, &merges);
                    let mut got = Vec::new();
                    merge_bytes_into(&bytes, &sing_u32, &map, &mut got);
                    assert_eq!(got, want, "2D shield mismatch trial={trial} len={len} bytes={bytes:?}");
                }
            }
            // Repeated identical byte runs (tie-breaking stress test)
            for b in 0..8u8 {
                for len in [4usize, 5, 6, 7, 15, 16, 33, 64] {
                    let bytes = vec![b; len];
                    let seq: Vec<u32> = vec![sing_u32[b as usize]; len];
                    let want = canonical(&seq, &merges);
                    let mut got = Vec::new();
                    merge_bytes_into(&bytes, &sing_u32, &map, &mut got);
                    assert_eq!(got, want, "2D shield repeat mismatch trial={trial} b={b} len={len}");
                }
            }
        }
    }

    /// A random vocabulary over the bytes `0..16` and its merges, in creation
    /// order or shuffled (a token may then be used by an earlier merge than
    /// the one that makes it). Returns the byte tokens and the merges.
    fn random_vocab(seed: &mut u64, n: usize, shuffled: bool) -> ([i32; 256], Vec<(u32, u32, u32)>) {
        let flip = (lcg(seed) as usize) % 256;
        let sing: [i32; 256] = std::array::from_fn(|b| (b ^ flip) as i32);
        let (mut merges, mut seen) = (Vec::new(), HashSet::new());
        let mut next = 256u32;
        while merges.len() < n {
            let mut pick = || match lcg(seed) % 4 {
                0 => (((lcg(seed) as usize) % 16) ^ flip) as u32,
                _ => 256 + (lcg(seed) as u32) % (next - 256).max(1),
            };
            let (a, b) = (pick().min(next - 1), pick().min(next - 1));
            if seen.insert((a, b)) {
                merges.push((a, b, next));
                next += 1;
            } else if merges.len() < 300 {
                // small vocabularies fill up: byte pairs first
                let (a, b) = ((merges.len() % 16 ^ flip) as u32, (merges.len() / 16 % 16 ^ flip) as u32);
                if seen.insert((a, b)) {
                    merges.push((a, b, next));
                    next += 1;
                }
            }
        }
        if shuffled {
            for i in (1..merges.len()).rev() {
                merges.swap(i, (lcg(seed) as usize) % (i + 1));
            }
        }
        (sing, merges)
    }

    /// The first pass over byte pairs for merges in any order (shields that
    /// do not know when a token was made), against the canonical merge.
    #[test]
    fn plain_shields_exact_fuzz() {
        let mut seed = 0x0DD_5EEDu64;
        for trial in 0..60 {
            let (sing, merges) = random_vocab(&mut seed, 200 + trial * 40, true);
            let mut map = MergeMap::new(&merges);
            assert!(map.init_byte_tables(&sing, &merges, is_monotonic(&merges, 256 + merges.len())));
            assert!(map.has_byte_shield);
            let rank = rank_map(&merges);
            let sing: [u32; 256] = sing.map(|t| t as u32);
            for i in 0..400 {
                let len = 1 + i % MAX_SMALL;
                let k = 1 + (lcg(&mut seed) as usize) % 16;
                let bytes: Vec<u8> = (0..len).map(|_| (lcg(&mut seed) as usize % k) as u8).collect();
                let seq: Vec<u32> = bytes.iter().map(|&b| sing[b as usize]).collect();
                let mut got = Vec::new();
                merge_bytes_into(&bytes, &sing, &map, &mut got);
                assert_eq!(got, canonical_ranked(&seq, &rank), "trial {trial} bytes {bytes:?}");
            }
        }
    }

    /// Sixteen words at a time against the canonical merge: vocabularies in
    /// creation order and shuffled, words of all lengths, unused lanes,
    /// groups that are not all there.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn lockstep_exact_fuzz() {
        use x16::{Grid, Words, GROUPS, LANES};
        let mut seed = 0x1616_1616u64;
        let mut g = Grid::new();
        for trial in 0..60 {
            let (sing, merges) = random_vocab(&mut seed, 900 + trial * 60, trial % 2 == 1);
            let mut map = MergeMap::new(&merges);
            assert!(map.init_byte_tables(&sing, &merges, is_monotonic(&merges, 256 + merges.len())));
            let sing: [u32; 256] = sing.map(|t| t as u32);
            let Some(bt) = map.x16_tables(&sing) else {
                assert!(!std::is_x86_feature_detected!("avx512vbmi"), "no tables for the kernel");
                return;
            };
            let rank = rank_map(&merges);
            for batch in 0..40 {
                let groups = 1 + batch % GROUPS;
                let mut w = Words { text: [[[0; 2]; LANES * GROUPS]; 2], len: [0; LANES * GROUPS] };
                let mut words = Vec::new();
                for i in 0..groups * LANES {
                    let k = 1 + (lcg(&mut seed) as usize) % 16;
                    let len = if lcg(&mut seed) % 9 == 0 { 0 } else { 1 + (lcg(&mut seed) as usize) % 31 };
                    // what follows a word does not matter
                    let all: [u8; 32] = std::array::from_fn(|_| (lcg(&mut seed) as usize % k) as u8);
                    for half in 0..2 {
                        for q in 0..2 {
                            w.text[half][i][q] = u64::from_le_bytes(all[16 * half + 8 * q..][..8].try_into().unwrap());
                        }
                    }
                    w.len[i] = len as u8;
                    words.push(all[..len].to_vec());
                }
                // SAFETY: `x16_tables` found the features
                unsafe { map.merge_x16(&bt, &w, groups, &mut g) };
                for (i, word) in words.iter().enumerate().filter(|(_, w)| !w.is_empty()) {
                    let seq: Vec<u32> = word.iter().map(|&b| sing[b as usize]).collect();
                    let mut out = [0u32; 32];
                    let n = g.take(i, &mut out) as usize;
                    assert_eq!(out[..n], canonical_ranked(&seq, &rank), "trial {trial} batch {batch} word {i} {word:?}");
                }
            }
        }
    }

    /// Streaming on a long repetitive run is O(n) and correct.
    #[test]
    fn streaming_long_run() {
        // a+a -> 256 ; collapses "aaaa..." pairwise
        let merges = vec![(97u32, 97u32, 256u32)];
        let st = StreamTables::new(&merges, 257);
        let seq: Vec<u32> = vec![97; 1000];
        let mut out = Vec::new();
        let (mut s, mut t) = (Vec::new(), Vec::new());
        st.merge_into(&seq, &mut out, &mut s, &mut t);
        // 1000 a's -> 500 X's (one pass merges all non-overlapping pairs)
        assert!(out.iter().all(|&x| x == 256));
        assert_eq!(out.len(), 500);
    }

    #[test]
    fn parallel_mergemap_matches_serial() {
        let mut seed = 0x9E37_79B9_1234_5678u64;
        // > 65,536 merges so both `dense_ov` and 16-partition parallel scatter fire!
        let mut merges: Vec<(u32, u32, u32)> = Vec::with_capacity(70_000);
        for i in 0..70_000u32 {
            let (t1, t2) = if i % 1000 == 7 && i > 100 {
                // Inject intentional duplicate pairs (must keep earliest rank).
                (merges[50].0, merges[50].1)
            } else if i >= 66_000 && i < 66_200 {
                // Force `dense_ov` (rank >= 65534 with both IDs < 1024).
                ((i - 66_000) % 50 + 10, ((i - 66_000) / 50) + 60)
            } else {
                let a = (lcg(&mut seed) as u32) % 90_000;
                let b = (lcg(&mut seed) as u32) % 90_000;
                (a, b)
            };
            // Non-linear target so both `allow_dense_remap = false` and `true` are tested.
            let tg = 256 + ((i.wrapping_mul(2654435761)) % 89_000);
            merges.push((t1, t2, tg));
        }
        for remap in [false, true] {
            let ser = MergeMap::new_with_opts(&merges, false, remap);
            let par = MergeMap::new_with_opts(&merges, true, remap);
            for &(t1, t2, _) in merges.iter().step_by(3) {
                assert_eq!(par.lookup_rank(t1, t2), ser.lookup_rank(t1, t2), "remap={remap} pair=({t1},{t2})");
            }
            for i in 66_000..66_200 {
                let (t1, t2, _) = merges[i];
                assert_eq!(par.lookup_rank(t1, t2), ser.lookup_rank(t1, t2), "dense_ov remap={remap}");
            }
            // Random negative lookups
            for _ in 0..5_000 {
                let a = (lcg(&mut seed) as u32) % 95_000;
                let b = (lcg(&mut seed) as u32) % 95_000;
                assert_eq!(par.lookup_rank(a, b), ser.lookup_rank(a, b), "neg remap={remap}");
            }
        }
    }

    /// Every configuration of the small kernel (`merge_small_ll_body!`): the
    /// single or two-pass pair lookup, early bucket prefetch and the bitmask
    /// gather on or off (all off = the previous version), plus the production
    /// instantiation and `merge_canonical`.
    fn small_kernel_all_paths(seq: &[u32], map: &MergeMap, want: &[u32], what: &str) {
        for mode in 0..3usize {
            for pf in [false, true] {
                for ag in [false, true] {
                    let mut v = seq.to_vec();
                    unsafe { merge_small_ll_knobs(&mut v, map, mode, pf, ag) };
                    assert_eq!(v, want, "{what}: small kernel mode {mode} pf {pf} ag {ag} differs\nseq={seq:?}");
                }
            }
        }
        let mut v = seq.to_vec();
        merge_small_canonical(&mut v, map);
        assert_eq!(v, want, "{what}: merge_small_canonical differs\nseq={seq:?}");
        let mut v = seq.to_vec();
        merge_canonical(&mut v, map, &mut CanonScratch::default());
        assert_eq!(v, want, "{what}: merge_canonical differs\nseq={seq:?}");
        small_kernel_x86_tiers(seq, map, want, what);
    }

    /// On x86_64, every small-kernel tier the CPU supports (the production
    /// dispatch runs only the best one).
    #[allow(unused_variables)]
    fn small_kernel_x86_tiers(seq: &[u32], map: &MergeMap, want: &[u32], what: &str) {
        #[cfg(target_arch = "x86_64")]
        {
            let has = |f: &str| match f {
                "bmi1" => std::is_x86_feature_detected!("bmi1"),
                "avx2" => std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2"),
                _ => std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("bmi2"),
            };
            let tiers: [(&str, bool, unsafe fn(&mut Vec<u32>, &MergeMap)); 4] = [
                ("default", true, merge_small_ll_default),
                ("bmi1", has("bmi1"), merge_small_ll_bmi1),
                ("avx2", has("bmi1") && has("avx2"), merge_small_ll_avx2),
                ("avx512", has("bmi1") && has("avx512"), merge_small_ll_avx512),
            ];
            for (name, ok, f) in tiers {
                if ok {
                    let mut v = seq.to_vec();
                    unsafe { f(&mut v, map) };
                    assert_eq!(v, want, "{what}: x86 {name} tier differs\nseq={seq:?}");
                }
            }
        }
    }

    /// Whether the production small kernel looks `seq`'s pairs up in two passes.
    fn takes_two_pass(seq: &[u32], map: &MergeMap) -> bool {
        let n = seq.len();
        let (mut or_did, mut sparse, mut gated) = (0u32, 0usize, 0usize);
        for (i, &x) in seq.iter().enumerate() {
            let d = map.dense_slot(x);
            or_did |= d;
            sparse += (d >= DENSE_N) as usize;
            if i > 0 {
                gated += ((map.lr_bits(seq[i - 1]) & 1) & (map.lr_bits(x) >> 1) == 0) as usize;
            }
        }
        (4..=MAX_SMALL).contains(&n) && or_did >= DENSE_N && small_two_pass(n, sparse, gated)
    }

    /// Whether the small kernel at knob mode 1 (always two-pass) runs the
    /// two-pass lookup on `seq`: every sequence of 4..=64 symbols that is not
    /// all-dense.
    fn mode1_two_pass(seq: &[u32], map: &MergeMap) -> bool {
        (4..=MAX_SMALL).contains(&seq.len()) && seq.iter().any(|&x| map.dense_slot(x) >= DENSE_N)
    }

    /// Small-kernel sequences for a merge table: random, `[a, b, a, b, ..]`
    /// repeats of merge pairs, `[x, x, ..]` runs (rank ties), and concatenated
    /// merge parts (mostly positive pairs), at every length 2..=64.
    fn small_kernel_seqs(seed: &mut u64, alphabet: &[u32], merges: &[(u32, u32, u32)], per_len: usize) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        for n in 2..=MAX_SMALL {
            let reps = if n == 4 || n == MAX_SMALL { 4 * per_len } else { per_len };
            for k in 0..reps {
                let seq: Vec<u32> = match k % 4 {
                    0 => (0..n).map(|_| alphabet[(lcg(seed) as usize) % alphabet.len()]).collect(),
                    1 => {
                        let (a, b, _) = merges[(lcg(seed) as usize) % merges.len()];
                        (0..n).map(|i| if i % 2 == 0 { a } else { b }).collect()
                    }
                    2 => {
                        let (a, _, _) = merges[(lcg(seed) as usize) % merges.len()];
                        vec![a; n]
                    }
                    _ => {
                        let mut v = Vec::with_capacity(n + 1);
                        while v.len() < n {
                            let (a, b, _) = merges[(lcg(seed) as usize) % merges.len()];
                            v.push(a);
                            v.push(b);
                        }
                        v.truncate(n);
                        v
                    }
                };
                out.push(seq);
            }
        }
        out
    }

    /// The small kernel's two-pass path is only taken by chunks with symbols
    /// outside `dense` (ids >= DENSE_N), which the tables above never produce.
    /// Random tables whose ids straddle DENSE_N (dense, sparse and mixed
    /// chunks; monotonic and rank-inverted), checked in every kernel
    /// configuration against brute-force canonical BPE.
    #[test]
    fn small_kernel_sparse_ids_match_canonical() {
        let mut seed = 0x5EED_0F_5BA75Eu64;
        let (mut n_seq, mut n_two, mut n_any) = (0usize, 0usize, 0usize);
        for round in 0..60 {
            // ids from a window that straddles DENSE_N, in shuffled order
            let lo = [0u32, 512, 900, 1000, 2000][round % 5];
            let span = 64 + (lcg(&mut seed) % 2500) as u32;
            let mut ids: Vec<u32> = (lo..lo + span).collect();
            for i in (1..ids.len()).rev() {
                ids.swap(i, (lcg(&mut seed) as usize) % (i + 1));
            }
            ids.retain(|&x| x != 0);
            let nbase = 4 + (lcg(&mut seed) as usize) % 60.min(ids.len() / 2);
            let base: Vec<u32> = ids[..nbase].to_vec();
            let mut pool = ids[nbase..].iter().copied();
            let mut live = base.clone();
            // (0, 0) merges at rank 0, so `dense[0]` (the two-pass path's
            // stand-in entry for sparse pairs) holds a real rank.
            let mut merges: Vec<(u32, u32, u32)> = vec![(0, 0, pool.next().unwrap())];
            live.push(0);
            let mut seen: HashSet<(u32, u32)> = [(0, 0)].into_iter().collect();
            let nmerges = 20 + (lcg(&mut seed) as usize) % 400;
            while merges.len() < nmerges {
                let a = live[(lcg(&mut seed) as usize) % live.len()];
                let b = live[(lcg(&mut seed) as usize) % live.len()];
                if !seen.insert((a, b)) {
                    continue;
                }
                let Some(t) = pool.next() else { break };
                merges.push((a, b, t));
                live.push(t);
            }
            let map = MergeMap::new(&merges);
            assert!(!map.buckets.is_empty());
            for seq in small_kernel_seqs(&mut seed, &live, &merges, 3) {
                let want = canonical(&seq, &merges);
                small_kernel_all_paths(&seq, &map, &want, "sparse-id table");
                n_two += takes_two_pass(&seq, &map) as usize;
                n_any += mode1_two_pass(&seq, &map) as usize;
                n_seq += 1;
            }
        }
        eprintln!("sparse-id tables: {n_seq} sequences, two-pass lookup in {n_two} (production rule), {n_any} (mode 1)");
        assert!(n_two > 1000, "two-pass lookup taken by only {n_two} sequences");
    }

    /// Dense pairs with rank >= DENSE_OVERFLOW live in the buckets (`dense` holds
    /// the DENSE_OVERFLOW marker); mix them into sparse chunks so the two-pass
    /// path's overflow decode runs.
    #[test]
    fn small_kernel_dense_overflow_match_canonical() {
        let mut seed = 0x0DE5_E0F1u64;
        let mut merges: Vec<(u32, u32, u32)> = vec![(0, 0, 299_999)];
        // 70_000 filler merges among sparse ids, then merges between dense ids.
        let mut next_id = 300_000u32;
        let sparse: Vec<u32> = (5_000..5_400).collect();
        let mut seen: HashSet<(u32, u32)> = HashSet::new();
        while merges.len() < 70_000 {
            let a = sparse[(lcg(&mut seed) as usize) % sparse.len()];
            let b = sparse[(lcg(&mut seed) as usize) % sparse.len()];
            if seen.insert((a, b)) {
                merges.push((a, b, next_id));
                next_id += 1;
            }
        }
        let dense_ids: Vec<u32> = (10..40).collect();
        let mut late: Vec<(u32, u32, u32)> = Vec::new();
        for &a in &dense_ids {
            for &b in &dense_ids {
                if (a + b) % 3 == 0 {
                    late.push((a, b, 100 + a * 64 + b));
                }
            }
        }
        // a few sparse-dense merges too, so mixed pairs merge
        for (i, &a) in dense_ids.iter().enumerate() {
            late.push((a, sparse[i], next_id));
            next_id += 1;
            late.push((sparse[i + 50], a, next_id));
            next_id += 1;
        }
        merges.extend(late.iter().copied());
        let mut alpha: Vec<u32> = dense_ids.clone();
        alpha.extend_from_slice(&sparse[..80]);
        alpha.push(0);
        // targets that never merge further: sparse under either slot mapping
        alpha.extend(300_000..300_012);
        let rank = rank_map(&merges);
        for remap in [false, true] {
            let map = MergeMap::new_with_opts(&merges, false, remap);
            assert!(map.has_dense_overflow && map.use_dense_remap == remap);
            let mut seqs = small_kernel_seqs(&mut seed, &alpha, &late, 16);
            // mostly never-merging sparse symbols with late (overflow-rank) merge
            // pairs in between: the production rule takes the two-pass lookup
            // and its overflow decode runs
            for _ in 0..2000 {
                let n = 4 + (lcg(&mut seed) as usize) % (MAX_SMALL - 3);
                let mut v = Vec::with_capacity(n + 1);
                while v.len() < n {
                    if lcg(&mut seed) % 3 == 0 {
                        let (a, b, _) = late[(lcg(&mut seed) as usize) % late.len()];
                        v.extend([a, b]);
                    } else {
                        v.extend([300_000 + (lcg(&mut seed) % 12) as u32, 300_000 + (lcg(&mut seed) % 12) as u32]);
                    }
                }
                v.truncate(n);
                seqs.push(v);
            }
            let (mut n_seq, mut n_two, mut n_any) = (0usize, 0usize, 0usize);
            for seq in seqs {
                let want = canonical_ranked(&seq, &rank);
                small_kernel_all_paths(&seq, &map, &want, "dense-overflow table");
                n_two += takes_two_pass(&seq, &map) as usize;
                n_any += mode1_two_pass(&seq, &map) as usize;
                n_seq += 1;
            }
            eprintln!("dense-overflow table, remap {remap}: {n_seq} sequences, two-pass lookup in {n_two} (production rule), {n_any} (mode 1)");
            assert!(n_two > 1000, "remap {remap}: two-pass lookup taken by only {n_two} sequences");
        }
    }

    /// Dense remapping (`use_dense_remap`: byte_fallback vocabs with non-linear
    /// targets), where `dense` slots go to the 1024 highest-degree tokens
    /// whatever their ids: tables with several thousand live tokens, so chunks
    /// mix remapped-dense and sparse symbols.
    #[test]
    fn small_kernel_dense_remap_match_canonical() {
        let mut seed = 0x4E3A_9D11u64;
        let (mut n_seq, mut n_two, mut n_any) = (0usize, 0usize, 0usize);
        for round in 0..4 {
            let mut ids: Vec<u32> = (1..60_000).collect();
            for i in (1..ids.len()).rev() {
                ids.swap(i, (lcg(&mut seed) as usize) % (i + 1));
            }
            let nbase = 1200 + 300 * round;
            let mut live: Vec<u32> = ids[..nbase].to_vec();
            let mut pool = ids[nbase..].iter().copied();
            let mut merges: Vec<(u32, u32, u32)> = Vec::new();
            let mut seen: HashSet<(u32, u32)> = HashSet::new();
            // self merges of the first base tokens (tie runs), then random pairs
            for &a in &live[..400] {
                seen.insert((a, a));
                merges.push((a, a, pool.next().unwrap()));
            }
            live.extend(merges.iter().map(|m| m.2));
            while merges.len() < 7000 {
                let a = live[(lcg(&mut seed) as usize) % live.len()];
                let b = live[(lcg(&mut seed) as usize) % live.len()];
                if seen.insert((a, b)) {
                    let t = pool.next().unwrap();
                    merges.push((a, b, t));
                    live.push(t);
                }
            }
            let map = MergeMap::new_with_opts(&merges, false, true);
            assert!(map.use_dense_remap && !map.buckets.is_empty());
            let rank = rank_map(&merges);
            for seq in small_kernel_seqs(&mut seed, &live, &merges, 6) {
                let want = canonical_ranked(&seq, &rank);
                small_kernel_all_paths(&seq, &map, &want, "dense-remap table");
                n_two += takes_two_pass(&seq, &map) as usize;
                n_any += mode1_two_pass(&seq, &map) as usize;
                n_seq += 1;
            }
        }
        eprintln!("dense-remap tables: {n_seq} sequences, two-pass lookup in {n_two} (production rule), {n_any} (mode 1)");
        assert!(n_two > 100, "two-pass lookup taken by only {n_two} sequences");
    }

    /// Real tokenizers (`TUETOKEN_TOKENIZERS=a.json,b.json`) against brute-force
    /// canonical BPE over their own merge list, in every small-kernel
    /// configuration: every merge pair as `[a, b]`, `[a, b, a, b]` and a 64-long
    /// `a b` repeat, a 2..=64 run of `a` for every merge `(a, a)` (rank ties),
    /// every single byte, every byte pair, and random sparse-id sequences.
    #[test]
    fn small_kernel_real_tables_exact() {
        let Ok(paths) = std::env::var("TUETOKEN_TOKENIZERS") else {
            eprintln!("small_kernel_real_tables_exact: TUETOKEN_TOKENIZERS not set, skipping");
            return;
        };
        for path in paths.split(',') {
            let t = crate::Tokenizer::new(path).unwrap();
            let map = &t.map;
            if map.buckets.is_empty() {
                eprintln!("{path}: skipped (no packed merge table)");
                continue;
            }
            let merges = &t.raw_merges;
            let rank: std::collections::HashMap<(u32, u32), (u32, u32)> =
                merges.iter().enumerate().map(|(i, &(a, b, tg))| ((a, b), (i as u32, tg))).collect();
            let brute = |seq: &[u32]| -> Vec<u32> {
                let mut v = seq.to_vec();
                loop {
                    let mut best = (u32::MAX, usize::MAX);
                    for i in 0..v.len().saturating_sub(1) {
                        if let Some(&(r, _)) = rank.get(&(v[i], v[i + 1])) {
                            if r < best.0 {
                                best = (r, i);
                            }
                        }
                    }
                    if best.1 == usize::MAX {
                        return v;
                    }
                    v[best.1] = rank[&(v[best.1], v[best.1 + 1])].1;
                    v.remove(best.1 + 1);
                }
            };
            let mut n_seq = 0usize;
            let mut check = |seq: &[u32], what: &str| {
                if seq.len() >= 2 {
                    small_kernel_all_paths(seq, map, &brute(seq), what);
                    n_seq += 1;
                }
            };
            for &(a, b, _) in merges.iter() {
                check(&[a, b], "pair");
                check(&[a, b, a, b], "pair x2");
                if a == b {
                    for n in [3usize, 4, 5, 7, 8, 15, 16, 31, 33, 63, 64] {
                        check(&vec![a; n], "tie run");
                    }
                }
            }
            for &(a, b, _) in merges.iter().step_by(97) {
                let v: Vec<u32> = (0..MAX_SMALL).map(|i| if i % 2 == 0 { a } else { b }).collect();
                check(&v, "pair x32");
            }
            let byte_ids: Vec<u32> = (0..256).filter(|&b| t.singleton[b] >= 0).map(|b| t.singleton_u32[b]).collect();
            for &x in &byte_ids {
                let mut v = vec![x];
                merge_canonical(&mut v, map, &mut CanonScratch::default()); // n = 1: untouched
                assert_eq!(v, [x]);
                for &y in &byte_ids {
                    check(&[x, y], "byte pair");
                }
            }
            let vocab = map.vocab_n as u32;
            let mut seed = 0xA11_5EED ^ vocab as u64;
            for _ in 0..20_000 {
                let n = 4 + (lcg(&mut seed) as usize) % (MAX_SMALL - 3);
                let v: Vec<u32> = (0..n).map(|_| DENSE_N + (lcg(&mut seed) as u32) % (vocab - DENSE_N)).collect();
                check(&v, "random sparse");
            }
            // Random strings: uniform random bytes (1..=64), random ASCII, and
            // random 1..=64-character text from mixed scripts (folds to <= 64
            // symbols). Each as byte singletons and folded through every kernel
            // configuration vs brute force (small kernel up to 64 symbols,
            // `merge_canonical` above), and through the miss path
            // (`process_chunk_impl`, fold + merge) at the previous version vs the
            // current one.
            let fold = t.char_fold.get_or_init(|| t.build_char_fold()).as_ref();
            let mut s = crate::Scratch::default();
            let mut cs = CanonScratch::default();
            const SCRIPTS: [(u32, u32); 8] = [
                (0x20, 0x7F),
                (0xA0, 0x24F),
                (0x370, 0x3FF),
                (0x400, 0x4FF),
                (0x600, 0x6FF),
                (0x3040, 0x30FF),
                (0x4E00, 0x9FFF),
                (0xAC00, 0xD7A3),
            ];
            let (mut n_str, mut n_two, mut n_any) = (0usize, 0usize, 0usize);
            for k in 0..30_000 {
                let len = 1 + (lcg(&mut seed) as usize) % MAX_SMALL;
                let text: Vec<u8> = match k % 3 {
                    0 => (0..len).map(|_| lcg(&mut seed) as u8).collect(),
                    1 => (0..len).map(|_| b' ' + (lcg(&mut seed) % 95) as u8).collect(),
                    _ => {
                        let mut st = String::new();
                        let mix = 1 + (lcg(&mut seed) as usize) % 3;
                        let pick: Vec<(u32, u32)> =
                            (0..mix).map(|_| SCRIPTS[(lcg(&mut seed) as usize) % SCRIPTS.len()]).collect();
                        while st.chars().count() < len {
                            let (lo, hi) = pick[(lcg(&mut seed) as usize) % pick.len()];
                            if let Some(ch) = char::from_u32(lo + (lcg(&mut seed) as u32) % (hi - lo + 1)) {
                                st.push(ch);
                            }
                        }
                        st.into_bytes()
                    }
                };
                let mut forms: Vec<Vec<u32>> = Vec::with_capacity(2);
                if text.iter().all(|&b| t.singleton[b as usize] >= 0) {
                    forms.push(text.iter().map(|&b| t.singleton_u32[b as usize]).collect());
                }
                if let Some(f) = fold {
                    if crate::has_non_ascii(&text) && crate::fold_chunk_into(&text, f, &t.singleton, &mut s.chunk) > 0 {
                        forms.push(s.chunk.clone());
                    }
                }
                for seq in &forms {
                    if seq.len() <= MAX_SMALL {
                        check(seq, "random string");
                        n_two += takes_two_pass(seq, map) as usize;
                        n_any += mode1_two_pass(seq, map) as usize;
                    } else {
                        let mut v = seq.clone();
                        merge_canonical(&mut v, map, &mut cs);
                        assert_eq!(v, brute(seq), "{path}: merge_canonical on random string {text:?}");
                    }
                }
                SMALL_KNOBS.with(|c| c.set(SMALL_KNOBS_PREVIOUS));
                s.out.clear();
                t.process_chunk_impl::<true>(&text, &mut s, crate::Merge::Auto);
                let prev = s.out.clone();
                SMALL_KNOBS.with(|c| c.set(usize::MAX));
                s.out.clear();
                t.process_chunk_impl::<true>(&text, &mut s, crate::Merge::Auto);
                assert_eq!(s.out, prev, "{path}: miss path differs from the previous version on {text:?}");
                n_str += 1;
            }
            eprintln!(
                "{path}: {n_seq} sequences x 14 kernel configurations match brute-force BPE \
                 (of the random strings' sequences, {n_two} take the two-pass lookup, {n_any} at mode 1); \
                 {n_str} random strings through the miss path match the previous version"
            );
        }
    }

    /// Every distinct pre-token chunk of every corpus (`TUETOKEN_CORPORA=a.txt,..`,
    /// whole files) for every tokenizer in `TUETOKEN_TOKENIZERS`: the folded and
    /// the byte-singleton symbol sequence of each chunk through every
    /// small-kernel configuration vs the heap merger (which shares no code with
    /// the small kernel; itself checked against brute force over the merge list
    /// up to 256 symbols), and the production miss path (`process_chunk_impl`)
    /// with the small kernel at the previous version vs the current one.
    #[test]
    fn small_kernel_corpus_chunks_exact() {
        let (Ok(paths), Ok(corpora)) = (std::env::var("TUETOKEN_TOKENIZERS"), std::env::var("TUETOKEN_CORPORA")) else {
            eprintln!("small_kernel_corpus_chunks_exact: TUETOKEN_TOKENIZERS / TUETOKEN_CORPORA not set, skipping");
            return;
        };
        for path in paths.split(',') {
            let t = crate::Tokenizer::new(path).unwrap();
            let fold = t.char_fold.get_or_init(|| t.build_char_fold()).as_ref();
            let mut s = crate::Scratch::default();
            let mut cs = CanonScratch::default();
            let rank: std::collections::HashMap<(u32, u32), (u32, u32)> =
                t.raw_merges.iter().enumerate().map(|(i, &(a, b, tg))| ((a, b), (i as u32, tg))).collect();
            let brute = |seq: &[u32]| -> Vec<u32> {
                let mut v = seq.to_vec();
                loop {
                    let mut best = (u32::MAX, usize::MAX);
                    for i in 0..v.len().saturating_sub(1) {
                        if let Some(&(r, _)) = rank.get(&(v[i], v[i + 1])) {
                            if r < best.0 {
                                best = (r, i);
                            }
                        }
                    }
                    if best.1 == usize::MAX {
                        return v;
                    }
                    v[best.1] = rank[&(v[best.1], v[best.1 + 1])].1;
                    v.remove(best.1 + 1);
                }
            };
            for cp in corpora.split(',') {
                let text = std::fs::read(cp).unwrap();
                let mut seen: HashSet<&[u8]> = HashSet::new();
                let (mut nchunk, mut nseq, mut nsparse, mut ntwo, mut nany) = (0usize, 0usize, 0usize, 0usize, 0usize);
                let mut pos = 0usize;
                while pos < text.len() {
                    let end = crate::pretok::next_chunk_end(t.kind, &text, pos);
                    let c = &text[pos..end];
                    pos = end;
                    if !seen.insert(c) {
                        continue;
                    }
                    nchunk += 1;
                    let mut forms: Vec<Vec<u32>> = Vec::with_capacity(2);
                    if let Some(f) = fold {
                        if crate::has_non_ascii(c) && crate::fold_chunk_into(c, f, &t.singleton, &mut s.chunk) > 0 {
                            forms.push(s.chunk.clone());
                        }
                    }
                    if c.iter().all(|&b| t.singleton[b as usize] >= 0) {
                        forms.push(c.iter().map(|&b| t.singleton_u32[b as usize]).collect());
                    }
                    for seq in &forms {
                        let mut want = seq.clone();
                        merge_canonical_heap(&mut want, &t.map, &mut cs);
                        if seq.len() <= 4 * MAX_SMALL {
                            assert_eq!(want, brute(seq), "{path} {cp}: heap merger vs brute force on {:?}", String::from_utf8_lossy(c));
                        }
                        if (2..=MAX_SMALL).contains(&seq.len()) && !t.map.buckets.is_empty() {
                            for mode in 0..3usize {
                                for pf in [false, true] {
                                    for ag in [false, true] {
                                        let mut v = seq.clone();
                                        unsafe { merge_small_ll_knobs(&mut v, &t.map, mode, pf, ag) };
                                        assert_eq!(v, want, "{path} {cp}: mode {mode} pf {pf} ag {ag} on {:?}", String::from_utf8_lossy(c));
                                    }
                                }
                            }
                            small_kernel_x86_tiers(seq, &t.map, &want, &format!("{path} {cp}"));
                            nseq += 1;
                            nsparse += seq.iter().any(|&x| t.map.dense_slot(x) >= DENSE_N) as usize;
                            ntwo += takes_two_pass(seq, &t.map) as usize;
                            nany += mode1_two_pass(seq, &t.map) as usize;
                        }
                        let mut v = seq.clone();
                        merge_canonical(&mut v, &t.map, &mut cs);
                        assert_eq!(v, want, "{path} {cp}: merge_canonical on {:?}", String::from_utf8_lossy(c));
                    }
                    SMALL_KNOBS.with(|k| k.set(SMALL_KNOBS_PREVIOUS));
                    s.out.clear();
                    t.process_chunk_impl::<true>(c, &mut s, crate::Merge::Auto);
                    let prev = s.out.clone();
                    SMALL_KNOBS.with(|k| k.set(usize::MAX));
                    s.out.clear();
                    t.process_chunk_impl::<true>(c, &mut s, crate::Merge::Auto);
                    assert_eq!(s.out, prev, "{path} {cp}: miss path differs from the previous version on {:?}", String::from_utf8_lossy(c));
                }
                eprintln!(
                    "{path} {cp}: {nchunk} distinct chunks, {nseq} small-kernel sequences ({nsparse} with sparse ids; \
                     two-pass lookup in {ntwo}, {nany} at mode 1) x 12 configurations exact; miss path matches the previous version"
                );
            }
        }
    }

    /// In-process A/B of the small kernel, previous version vs current, on the
    /// cold path (`TUETOKEN_TOKENIZERS`, `TUETOKEN_CORPORA`, first `COLD_AB_MB`
    /// MB of each corpus, `COLD_AB_REPS` rounds):
    /// - miss path: `process_chunk_impl` (fold + merge + emit) over every
    ///   distinct chunk that misses the load-time chunk table, fold table built;
    /// - end to end: a fresh tokenizer encodes the text once (every cache miss
    ///   goes through the miss path, the fold is built lazily as in production).
    /// Each round runs A B B A (or B A A B), so it also yields an A/A ratio;
    /// reported: min time per item and the median of the per-round speedups.
    /// Both arms go through the test-only knob instantiation, so the A arm is
    /// the previous version's algorithm with the current kernel's setup
    /// counters, not the previous build: a quick relative check; compare
    /// against a build of the previous version for before/after numbers.
    /// `cargo test --release --lib cold_ab -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn cold_ab() {
        let (Ok(paths), Ok(corpora)) = (std::env::var("TUETOKEN_TOKENIZERS"), std::env::var("TUETOKEN_CORPORA")) else {
            eprintln!("cold_ab: set TUETOKEN_TOKENIZERS and TUETOKEN_CORPORA");
            return;
        };
        let mb: usize = std::env::var("COLD_AB_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let reps: usize = std::env::var("COLD_AB_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(9);
        let (prev, cur) = (SMALL_KNOBS_PREVIOUS, SMALL_KNOBS_CURRENT);
        // rows of [a1, b1, b2, a2] seconds -> (min a, min b, median a/b - 1, median a1/a2 - 1)
        let summarize = |rows: &[[f64; 4]]| {
            let med = |mut v: Vec<f64>| {
                v.sort_by(|x, y| x.partial_cmp(y).unwrap());
                v[v.len() / 2] - 1.0
            };
            let mina = rows.iter().map(|r| r[0].min(r[3])).fold(f64::MAX, f64::min);
            let minb = rows.iter().map(|r| r[1].min(r[2])).fold(f64::MAX, f64::min);
            (mina, minb, med(rows.iter().map(|r| (r[0] + r[3]) / (r[1] + r[2])).collect()), med(rows.iter().map(|r| r[0] / r[3]).collect()))
        };
        let abba = |run: &mut dyn FnMut(usize) -> f64| -> Vec<[f64; 4]> {
            (0..reps)
                .map(|rep| {
                    if rep % 2 == 0 {
                        let (a1, b1, b2, a2) = (run(prev), run(cur), run(cur), run(prev));
                        [a1, b1, b2, a2]
                    } else {
                        let (b1, a1, a2, b2) = (run(cur), run(prev), run(prev), run(cur));
                        [a1, b1, b2, a2]
                    }
                })
                .collect()
        };
        for path in paths.split(',') {
            let tn = std::path::Path::new(path).file_name().unwrap().to_string_lossy().into_owned();
            let t = crate::Tokenizer::new(path).unwrap();
            let _ = t.char_fold.get_or_init(|| t.build_char_fold());
            for cp in corpora.split(',') {
                let all = std::fs::read(cp).unwrap();
                let mut end = (mb << 20).min(all.len());
                while end < all.len() && (all[end] & 0xC0) == 0x80 {
                    end += 1;
                }
                let text = &all[..end];
                let mut seen: HashSet<&[u8]> = HashSet::new();
                let mut chunks: Vec<&[u8]> = Vec::new();
                let mut pos = 0usize;
                while pos < text.len() {
                    let e = crate::pretok::next_chunk_end(t.kind, text, pos);
                    let c = &text[pos..e];
                    pos = e;
                    if c.len() <= crate::chunk_table::MAX_KEY {
                        let (lo, hi) = crate::chunk_table::pack(c);
                        if t.chunk_table.get(lo, hi).is_some() {
                            continue;
                        }
                    }
                    if seen.insert(c) {
                        chunks.push(c);
                    }
                }
                let mut s = crate::Scratch::default();
                let rows = abba(&mut |k| {
                    SMALL_KNOBS.with(|c| c.set(k));
                    let t0 = std::time::Instant::now();
                    for c in &chunks {
                        s.out.clear();
                        t.process_chunk_impl::<true>(c, &mut s, crate::Merge::Auto);
                        std::hint::black_box(&s.out);
                    }
                    t0.elapsed().as_secs_f64()
                });
                let (ma, mbt, sp, aa) = summarize(&rows);
                let nc = chunks.len() as f64;
                let rows_e2e = abba(&mut |k| {
                    let t = crate::Tokenizer::new(path).unwrap();
                    let mut s = crate::Scratch::default();
                    s.dyn_cache.claim(t.uid);
                    SMALL_KNOBS.with(|c| c.set(k));
                    let t0 = std::time::Instant::now();
                    t.encode_range(text, 0, text.len(), &mut s);
                    let e = t0.elapsed().as_secs_f64();
                    std::hint::black_box(&s.out);
                    e
                });
                SMALL_KNOBS.with(|c| c.set(usize::MAX));
                let (ea, eb, esp, eaa) = summarize(&rows_e2e);
                let name = std::path::Path::new(cp).file_name().unwrap().to_string_lossy().into_owned();
                let mbs = |x: f64| text.len() as f64 / x / 1e6;
                println!(
                    "{tn:12} {name:7} miss path ({} chunks): {:6.1} -> {:6.1} ns/chunk, {:+5.1}% (A/A {:+4.1}%) | cold e2e: {:6.1} -> {:6.1} MB/s, {:+5.1}% (A/A {:+4.1}%)",
                    chunks.len(), ma * 1e9 / nc, mbt * 1e9 / nc, sp * 100.0, aa * 100.0, mbs(ea), mbs(eb), esp * 100.0, eaa * 100.0
                );
            }
        }
    }
}
