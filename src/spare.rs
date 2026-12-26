//! Memory of freed arrays, kept for the next ones.
//!
//! A large block goes back to the operating system when it is freed, and a new
//! one costs a page fault and the clearing of memory for each of its pages. For
//! padded batches this takes longer than the encoding. A loop over batches needs
//! blocks of about the same size again and again, so a few of them stay here.
use std::alloc::Layout;
use std::mem::{align_of, size_of, ManuallyDrop};
use std::sync::{Mutex, MutexGuard};

/// The allocator itself keeps blocks below this size.
const MIN: usize = 128 << 10;
/// The most to keep: bytes in all, and blocks.
const MAX_BYTES: usize = 64 << 20;
const MAX_BLOCKS: usize = 8;

struct Block {
    ptr: *mut u8,
    layout: Layout,
    /// bytes at the start that have been written to
    used: usize,
}

// SAFETY: a block has one owner, like a vector
unsafe impl Send for Block {}

/// The oldest block first.
static KEPT: Mutex<Vec<Block>> = Mutex::new(Vec::new());

/// `None` if another thread is here: nobody waits for this (a thread that was
/// here during a `fork` never leaves in the child).
fn kept() -> Option<MutexGuard<'static, Vec<Block>>> {
    KEPT.try_lock().ok()
}

/// The size of the block for `bytes` bytes: there are four sizes per power of
/// two. The unused end costs nothing, and the next array, which may be somewhat
/// longer, fits as well.
fn block_size(bytes: usize) -> usize {
    let step = bytes.next_power_of_two() / 8;
    bytes.div_ceil(step) * step
}

/// An empty vector for at least `cap` elements, and how many bytes at its start
/// have been written to before (0 for new memory).
pub(crate) fn vec<T: Copy>(cap: usize) -> (Vec<T>, usize) {
    let (size, need) = (size_of::<T>(), cap.saturating_mul(size_of::<T>()));
    if !(MIN..=MAX_BYTES).contains(&need) {
        return (Vec::with_capacity(cap), 0);
    }
    if let Some(mut kept) = kept() {
        let fits = |l: Layout| l.align() == align_of::<T>() && l.size() % size == 0 && (need..=need * 4).contains(&l.size());
        // the last one freed is the one most likely to be in the CPU's caches
        let last = (0..kept.len()).rev().find(|&i| fits(kept[i].layout));
        if let Some(b) = last.map(|i| kept.remove(i)) {
            // SAFETY: the memory of a vector with this layout, from `keep`
            return (unsafe { Vec::from_raw_parts(b.ptr as *mut T, 0, b.layout.size() / size) }, b.used);
        }
    }
    (Vec::with_capacity(block_size(need) / size), 0)
}

/// Take a vector that is not needed any more. One of another size than those of
/// `vec` is freed: whoever made it will not ask here for the next one.
pub(crate) fn keep<T: Copy>(v: Vec<T>) {
    let Ok(layout) = Layout::array::<T>(v.capacity()) else { return };
    if !(MIN..=MAX_BYTES).contains(&layout.size()) || layout.size() != block_size(layout.size()) {
        return;
    }
    let mut old = Vec::new();
    if let Some(mut kept) = kept() {
        let mut v = ManuallyDrop::new(v);
        kept.push(Block { ptr: v.as_mut_ptr() as *mut u8, layout, used: v.len() * size_of::<T>() });
        while kept.len() > MAX_BLOCKS || kept.iter().map(|b| b.layout.size()).sum::<usize>() > MAX_BYTES {
            old.push(kept.remove(0));
        }
    }
    for b in old {
        // SAFETY: the memory of a vector with this layout, which nobody else has
        unsafe { std::alloc::dealloc(b.ptr, b.layout) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vectors from several threads never share memory, and hold what they
    /// must; what is kept stays within the limits.
    #[test]
    fn spare_blocks_have_one_owner() {
        fn turn<T: Copy + PartialEq + From<u8> + Send>(seed: &mut u64, mine: &mut Vec<(Vec<T>, u8)>) {
            let mut next = |n: usize| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (*seed >> 33) as usize % n
            };
            if mine.len() < 3 || next(2) == 0 {
                let cap = [100, 40_000, 200_000, 3_000_000][next(4)] + next(50_000);
                let (mut v, used) = vec::<T>(cap);
                assert!(v.is_empty() && v.capacity() >= cap && used <= v.capacity() * size_of::<T>());
                let tag = next(256) as u8;
                v.resize(cap / (1 + next(3)), T::from(tag));
                mine.push((v, tag));
            } else {
                let (v, tag) = mine.swap_remove(next(mine.len()));
                assert!(v.iter().all(|&x| x == T::from(tag)));
                if next(5) > 0 {
                    keep(v);
                }
            }
        }
        std::thread::scope(|sc| {
            for t in 0..6u64 {
                sc.spawn(move || {
                    let mut seed = t + 1;
                    let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
                    for _ in 0..150 {
                        turn::<u8>(&mut seed, &mut a);
                        turn::<u32>(&mut seed, &mut b);
                        turn::<i64>(&mut seed, &mut c);
                    }
                });
            }
        });
        let kept = KEPT.lock().unwrap();
        assert!(kept.len() <= MAX_BLOCKS && kept.iter().map(|b| b.layout.size()).sum::<usize>() <= MAX_BYTES);
        assert!(kept.iter().all(|b| b.used <= b.layout.size() && b.layout.size() >= MIN));
    }

    #[test]
    fn spare_sizes() {
        for need in (MIN..MAX_BYTES).step_by(99_991).chain((17..=26).flat_map(|k| [(1 << k) - 1, 1 << k, (1 << k) + 1])) {
            let b = block_size(need);
            assert!(b >= need && b <= need + need / 4 + 8 && b % 8 == 0 && block_size(b) == b, "{need} {b}");
        }
    }

    /// The next vector of a size gets the memory of the last one.
    #[test]
    fn spare_memory_comes_back() {
        // other tests use this too: try until they leave a block alone
        let again = (0..200).any(|_| {
            let (mut v, _) = vec::<u16>(5_000_000);
            v.push(7);
            let p = v.as_ptr();
            keep(v);
            let (w, used) = vec::<u16>(4_900_000);
            w.as_ptr() == p && used == 2
        });
        assert!(again);
    }
}
