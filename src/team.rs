//! Run a closure on several threads at once, the calling thread included.
//!
//! `rayon::broadcast` wakes every thread of the pool and waits until each of
//! them has been there, also those that wake up when the work is done. For a
//! batch of 100 KB this takes longer than the work. Here the caller starts at
//! once, a thread that has woken up wakes the next ones, and one that comes
//! too late is not waited for: with little work the caller does it alone.
use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};

/// Bit of `Shared::inside`: the caller lets nobody in any more.
const CLOSED: usize = 1 << (usize::BITS - 1);

type Work<'a> = dyn Fn() + Sync + 'a;

struct Shared {
    /// how many helpers are in `work`, and `CLOSED`
    inside: AtomicUsize,
    /// helpers that have not been called yet
    to_call: AtomicIsize,
    /// valid until the caller has seen `inside == CLOSED`
    work: *const Work<'static>,
    caller: std::thread::Thread,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: `work` is `Sync` and only used by a helper that is `inside`
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// Call up to `n` more helpers from `pool`, or from the pool of this thread.
    fn call(self: &Arc<Self>, n: usize, pool: Option<&rayon::ThreadPool>) {
        for _ in 0..n {
            if self.to_call.fetch_sub(1, Relaxed) <= 0 {
                return;
            }
            let me = self.clone();
            match pool {
                Some(p) => p.spawn(move || me.help()),
                None => rayon::spawn(move || me.help()),
            }
        }
    }

    fn help(self: Arc<Self>) {
        let mut v = self.inside.load(Relaxed);
        loop {
            if v & CLOSED != 0 {
                return;
            }
            match self.inside.compare_exchange_weak(v, v + 1, Acquire, Relaxed) {
                Ok(_) => break,
                Err(now) => v = now,
            }
        }
        self.call(2, None);
        // SAFETY: `inside` counts this thread, so the caller is still in `run`
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| unsafe { (*self.work)() })) {
            *self.panic.lock().unwrap_or_else(|e| e.into_inner()) = Some(p);
        }
        if self.inside.fetch_sub(1, Release) == CLOSED + 1 {
            self.caller.unpark();
        }
    }
}

/// `work()` on this thread and at the same time on up to `helpers` threads of
/// `pool` (of rayon's global one if `None`), as soon as they wake up. `work`
/// has to share out its tasks itself, and to return when there are none left.
/// Must not be called on a thread of the pool.
pub(crate) fn run(helpers: usize, pool: Option<&rayon::ThreadPool>, work: &Work<'_>) {
    if helpers == 0 {
        return work();
    }
    let shared = Arc::new(Shared {
        inside: AtomicUsize::new(0),
        to_call: AtomicIsize::new(helpers.min(1 << 16) as isize),
        // SAFETY: only forgets the lifetime; `Close` keeps to it
        work: unsafe { std::mem::transmute::<*const Work<'_>, *const Work<'static>>(work) },
        caller: std::thread::current(),
        panic: Mutex::new(None),
    });
    /// Lets no helper in any more, and waits for those that are inside.
    struct Close<'a>(&'a Shared);
    impl Drop for Close<'_> {
        fn drop(&mut self) {
            self.0.inside.fetch_or(CLOSED, AcqRel);
            let mut tries = 0u32;
            while self.0.inside.load(Acquire) != CLOSED {
                tries += 1;
                if tries < 4000 {
                    std::hint::spin_loop();
                } else {
                    std::thread::park();
                }
            }
        }
    }
    let close = Close(&shared);
    shared.call(2, pool);
    work();
    drop(close);
    let panic = shared.panic.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(p) = panic {
        resume_unwind(p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every task is done exactly once before `run` returns, for any amount
    /// of work and from several callers at once.
    #[test]
    fn team_does_every_task() {
        std::thread::scope(|sc| {
            for seed in 0..4u64 {
                sc.spawn(move || {
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
                    for i in 0..6000u64 {
                        let ntask = ((i * 7 + seed) % 40) as usize;
                        let spin = (i * 13 + seed) % 400;
                        let next = AtomicUsize::new(0);
                        let done: Vec<AtomicUsize> = (0..ntask).map(|_| AtomicUsize::new(0)).collect();
                        run((i % 6) as usize, (i % 2 == 0).then_some(&pool), &|| loop {
                            let k = next.fetch_add(1, Relaxed);
                            if k >= ntask {
                                break;
                            }
                            (0..spin).for_each(|_| std::hint::spin_loop());
                            done[k].fetch_add(1, Relaxed);
                        });
                        assert!(done.iter().all(|d| d.load(Relaxed) == 1), "{i}");
                    }
                });
            }
        });
    }

    /// A panic in any thread reaches the caller, after all have left.
    #[test]
    fn team_passes_panics_on() {
        for bad in 0..12 {
            let (next, inside) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let r = catch_unwind(AssertUnwindSafe(|| {
                run(3, None, &|| loop {
                    let k = next.fetch_add(1, Relaxed);
                    if k >= 12 {
                        break;
                    }
                    inside.fetch_add(1, SeqCst);
                    std::thread::sleep(std::time::Duration::from_micros(200));
                    inside.fetch_sub(1, SeqCst);
                    assert!(k != bad, "task {k}");
                })
            }));
            assert!(r.is_err(), "{bad}");
            assert_eq!(inside.load(SeqCst), 0);
        }
    }
}
