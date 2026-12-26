//! One array from the results of parallel tasks, in the order of the tasks.
//!
//! The threads take the tasks one after the other. A result goes to its place
//! as soon as the lengths of all results before it are known. Until then the
//! thread that made it keeps it and takes the next task, so that no buffer
//! wanders from core to core.
//!
//! A large array is fresh memory in pages of 2 MiB (Linux), and results that
//! are neighbours are ready at about the same time. If their threads ran into
//! the same missing page, the kernel would clear a page for each of them and
//! throw away all but one. So each page is touched by the one thread that
//! claims it, usually before a result arrives there.
use super::OutTok;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::Mutex;

const PAGE: usize = 21;
/// Arrays below this size are not worth the bookkeeping.
const PAGES_MIN: usize = 4 << 20;

/// The 2 MiB pages of an array: 0 = missing, 1 = a thread is at it, 2 = there.
struct Pages {
    addr: usize,
    bytes: usize,
    state: Vec<AtomicU8>,
    /// pages before this one are taken
    next: AtomicUsize,
}

impl Pages {
    /// For an array whose first `used` bytes have been written to before.
    fn new(addr: usize, bytes: usize, used: usize) -> Self {
        let n = if cfg!(target_os = "linux") && bytes >= PAGES_MIN { ((addr + bytes - 1) >> PAGE) - (addr >> PAGE) + 1 } else { 0 };
        let there = if used == 0 { 0 } else { ((addr + used - 1) >> PAGE) - (addr >> PAGE) + 1 };
        let state = (0..n).map(|i| AtomicU8::new(if i < there { 2 } else { 0 })).collect();
        Pages { addr, bytes, state, next: AtomicUsize::new(there) }
    }

    /// Page of byte `at` of the array.
    fn of(&self, at: usize) -> usize {
        ((self.addr + at) >> PAGE) - (self.addr >> PAGE)
    }

    /// Touch page `i` if nobody has. False if another thread is doing it.
    fn take(&self, i: usize) -> bool {
        match self.state[i].compare_exchange(0, 1, Acquire, Acquire) {
            Ok(_) => {
                let p = (((self.addr >> PAGE) + i) << PAGE).max(self.addr);
                // SAFETY: inside the array; nothing is written to a page
                // before its state is 2
                unsafe { std::ptr::write_volatile(p as *mut u8, 0) };
                self.state[i].store(2, Release);
                true
            }
            Err(now) => now == 2,
        }
    }

    /// May bytes `lo..hi` be written? Touches their missing pages.
    fn ready(&self, lo: usize, hi: usize) -> bool {
        self.state.is_empty() || lo == hi || (self.of(lo)..=self.of(hi - 1)).fold(true, |ok, i| self.take(i) && ok)
    }

    /// Touch the first missing page before byte `upto`, if there is one.
    fn prepare(&self, upto: usize) {
        if self.state.is_empty() || upto == 0 {
            return;
        }
        let last = self.of(upto.min(self.bytes) - 1);
        let mut i = self.next.load(Relaxed);
        while i <= last {
            let missing = self.state[i].load(Relaxed) == 0;
            self.next.fetch_max(i + 1, Relaxed);
            if missing {
                self.take(i);
                return;
            }
            i += 1;
        }
    }
}

/// The array and what is known about its parts.
pub(crate) struct Ordered<O> {
    out: Vec<O>,
    ptr: *mut O,
    cap: usize,
    threads: usize,
    next: AtomicUsize,
    /// length of each result, and where it ends (`UNK`: not known)
    len: Vec<AtomicU64>,
    end: Vec<AtomicU64>,
    /// the array is too small
    full: AtomicBool,
    /// results that no thread could put into the array
    left: Mutex<Vec<(usize, Vec<u32>)>>,
    pages: Pages,
}

const UNK: u64 = u64::MAX;

// SAFETY: threads write disjoint parts of the array through `ptr`.
unsafe impl<O: OutTok> Sync for Ordered<O> {}

impl<O: OutTok> Ordered<O> {
    /// For `tasks` results of at most `cap` tokens (likely; more are allowed)
    /// made by `threads` threads.
    pub(crate) fn new(tasks: usize, cap: usize, threads: usize) -> Self {
        let (mut out, used) = crate::spare::vec::<O>(cap);
        let ptr = out.as_mut_ptr();
        let bytes = cap * std::mem::size_of::<O>();
        if used == 0 {
            crate::chunk_table::advise_hugepage(ptr as *mut u8, bytes);
        }
        let unknown = || (0..tasks).map(|_| AtomicU64::new(UNK)).collect();
        Ordered {
            out,
            ptr,
            cap,
            threads: threads.max(1),
            next: AtomicUsize::new(0),
            len: unknown(),
            end: unknown(),
            full: AtomicBool::new(false),
            left: Mutex::new(Vec::new()),
            pages: Pages::new(ptr as usize, bytes, used),
        }
    }

    /// The next task.
    pub(crate) fn take(&self) -> Option<usize> {
        let k = self.next.fetch_add(1, Relaxed);
        (k < self.len.len()).then_some(k)
    }

    /// Where result `k` begins, if all results before it are there.
    fn start(&self, k: usize) -> Option<usize> {
        let mut sum = 0;
        for i in (0..k).rev() {
            let e = self.end[i].load(Acquire);
            if e != UNK {
                return Some((e + sum) as usize);
            }
            let n = self.len[i].load(Acquire);
            if n == UNK {
                return None;
            }
            sum += n;
        }
        Some(sum as usize)
    }

    /// Put result `k` into the array if that is possible now.
    fn place(&self, k: usize, v: &[u32]) -> bool {
        let Some(at) = self.start(k) else { return false };
        let end = at + v.len();
        if end > self.cap {
            self.full.store(true, Relaxed);
            return false;
        }
        self.end[k].store(end as u64, Release);
        let size = std::mem::size_of::<O>();
        if !self.pages.ready(at * size, end * size) {
            return false;
        }
        // SAFETY: `at..end` is within the capacity and belongs to result `k`
        unsafe { O::put(v, self.ptr.add(at)) };
        true
    }

    /// Prepare the page that will be needed next: results come in for two
    /// more rounds of all threads, or up to the likely end.
    fn look_ahead(&self, k: usize, end: usize) {
        let each = end / (k + 1) + 1;
        let more = (2 * self.threads).min(self.len.len() - 1 - k);
        self.pages.prepare((end + each * more).min(self.cap) * std::mem::size_of::<O>());
    }

    /// One thread's share of the work: `task(k, v)` appends result `k` to the
    /// empty `v`. `spare` are buffers of this thread to use.
    pub(crate) fn work(&self, spare: &mut Vec<Vec<u32>>, mut task: impl FnMut(usize, &mut Vec<u32>)) {
        /// how long to wait for the last tasks of other threads
        const LINGER: std::time::Duration = std::time::Duration::from_micros(300);
        let mut wait: VecDeque<(usize, Vec<u32>)> = VecDeque::new();
        // `cap` is a generous bound: about 3/8 of it are used
        let first = self.cap / 8 * 3 / self.len.len().max(1) * self.threads;
        self.pages.prepare(first.min(self.cap) * std::mem::size_of::<O>());
        let settle = |wait: &mut VecDeque<(usize, Vec<u32>)>, spare: &mut Vec<Vec<u32>>| {
            while wait.front().is_some_and(|(k, v)| self.place(*k, v)) {
                spare.extend(wait.pop_front().map(|(_, v)| v));
            }
        };
        while let Some(k) = self.take() {
            let mut v = spare.pop().unwrap_or_default();
            v.clear();
            task(k, &mut v);
            self.len[k].store(v.len() as u64, Release);
            wait.push_back((k, v));
            settle(&mut wait, spare);
            let end = self.end[k].load(Relaxed);
            if end != UNK {
                self.look_ahead(k, end as usize);
            }
        }
        // All tasks are taken: what is missing comes soon.
        let begin = std::time::Instant::now();
        while !wait.is_empty() && !self.full.load(Relaxed) && begin.elapsed() < LINGER {
            for _ in 0..32 {
                std::hint::spin_loop();
            }
            settle(&mut wait, spare);
        }
        if !wait.is_empty() {
            self.left.lock().unwrap_or_else(|e| e.into_inner()).extend(wait);
        }
    }

    /// The array, after all threads have come back.
    pub(crate) fn finish(mut self) -> Vec<O> {
        use rayon::prelude::*;
        struct At<O>(*mut O);
        // SAFETY: as for `Ordered`
        unsafe impl<O> Sync for At<O> {}
        impl<O> At<O> {
            /// SAFETY: `i` is inside the array.
            unsafe fn at(&self, i: usize) -> *mut O {
                self.0.add(i)
            }
        }
        let mut ends = Vec::with_capacity(self.len.len());
        let mut total = 0usize;
        for n in &self.len {
            total += n.load(Relaxed) as usize;
            ends.push(total);
        }
        let start = |k: usize| if k == 0 { 0 } else { ends[k - 1] };
        let left = std::mem::take(&mut self.left).into_inner().unwrap_or_else(|e| e.into_inner());
        let mut out = std::mem::take(&mut self.out);
        let from = At(self.ptr);
        // SAFETY: the place of result `k`, within the capacity of `to`
        let put = |to: &At<O>| {
            let one = |(k, v): &(usize, Vec<u32>)| unsafe { O::put(v, to.at(start(*k))) };
            // usually there is nothing left, or little
            if left.iter().map(|(_, v)| v.len()).sum::<usize>() < 1 << 18 {
                left.iter().for_each(one);
            } else {
                left.par_iter().for_each(one);
            }
        };
        if total <= self.cap {
            put(&from);
            // SAFETY: every result is in its place
            unsafe { out.set_len(total) };
            return out;
        }
        // more tokens than expected: a larger array
        let mut all: Vec<O> = Vec::with_capacity(total);
        let to = At(all.as_mut_ptr());
        let mut placed = vec![true; ends.len()];
        left.iter().for_each(|(k, _)| placed[*k] = false);
        (0..ends.len()).into_par_iter().filter(|&k| placed[k]).for_each(|k| {
            // SAFETY: a result is in `left` or in its place in `out`
            unsafe { std::ptr::copy_nonoverlapping(from.at(start(k)) as *const O, to.at(start(k)), ends[k] - start(k)) }
        });
        put(&to);
        // SAFETY: as above
        unsafe { all.set_len(total) };
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// Results of `lens` made by `threads` threads, against the plain loop.
    fn check<O: OutTok + PartialEq + std::fmt::Debug>(lens: &[usize], cap: usize, threads: usize, slow: usize) {
        let value = |k: usize, i: usize| ((k * 7919 + i) % 65_521) as u32;
        let ord = Ordered::<O>::new(lens.len(), cap, threads);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| {
                    let mut spare = Vec::new();
                    ord.work(&mut spare, |k, v| {
                        assert!(v.is_empty());
                        if k % 37 == slow {
                            std::thread::sleep(std::time::Duration::from_micros(700));
                        }
                        v.extend((0..lens[k]).map(|i| value(k, i)));
                    });
                });
            }
        });
        let got = ord.finish();
        let want: Vec<u32> = lens.iter().enumerate().flat_map(|(k, &n)| (0..n).map(move |i| value(k, i))).collect();
        assert_eq!(got.len(), want.len());
        assert!(got == O::from_u32(want), "{threads} threads, {} tasks, cap {cap}", lens.len());
    }

    #[test]
    fn ordered_equals_loop() {
        let mut s = 5u64;
        for round in 0..60usize {
            let tasks = 1 + lcg(&mut s) as usize % 200;
            let max = [1, 50, 4000, 60_000][round % 4];
            let lens: Vec<usize> = (0..tasks).map(|_| if lcg(&mut s) % 7 == 0 { 0 } else { lcg(&mut s) as usize % max }).collect();
            let total: usize = lens.iter().sum();
            // enough, just enough, too small, nothing
            let cap = [total * 3 + 64, total, total / 2, 0][round / 4 % 4];
            let threads = 1 + lcg(&mut s) as usize % 12;
            let slow = if round % 3 == 0 { 5 } else { 99 };
            check::<u32>(&lens, cap, threads, slow);
            check::<u16>(&lens, cap, threads, slow);
        }
    }

    /// Every page is touched once, whoever comes first.
    #[test]
    fn pages_are_taken_once() {
        let mut v: Vec<u8> = Vec::with_capacity(64 << 20);
        let p = Pages::new(v.as_mut_ptr() as usize, 64 << 20, 0);
        assert_eq!(p.state.len() >= 32, cfg!(target_os = "linux"));
        let own = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for t in 0..8usize {
                let (p, own) = (&p, &own);
                sc.spawn(move || {
                    for i in 0..p.state.len() {
                        let i = (i * 5 + t * 3) % p.state.len();
                        own.fetch_add((p.state[i].load(Relaxed) == 0) as usize, Relaxed);
                        p.prepare((i + 1) << PAGE);
                        while !p.take(i) {
                            std::hint::spin_loop();
                        }
                    }
                });
            }
        });
        assert!(p.state.iter().all(|s| s.load(Relaxed) == 2));
        assert!(own.load(Relaxed) >= 1 || p.state.is_empty());
    }
}
