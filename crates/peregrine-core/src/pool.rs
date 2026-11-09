//! A persistent worker pool with exactly one fork–join per matmul.
//!
//! # Why not rayon, and why not `thread::scope`
//!
//! rayon is excluded by the spec: its work-stealing gives neither a stable thread
//! count nor a predictable barrier count, and this engine *reports* both as measured
//! quantities. A figure that changes with the scheduler's mood is not a measurement.
//!
//! `std::thread::scope` is safe and would need no unsafe code at all, but it spawns
//! and joins on every call. A single decode step runs seven matmuls in each of 32
//! layers — 224 fork–joins per token. At the ~25 µs it costs macOS to create a
//! thread that is 5.6 ms per token against a step budget of roughly 30 ms: a fifth
//! of the time spent creating threads that do 130 µs of work each. The workers here
//! are created once per session and park on a condvar between matmuls.
//!
//! # Partitioning
//!
//! Output rows are split into `n` contiguous ranges, each worker runs its range to
//! completion, and the call returns when all have. There is no stealing and no
//! per-row synchronisation: the ranges are disjoint by construction, which is what
//! makes the raw-pointer writes in `matmul` sound.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A type-erased `Fn(worker_index, worker_count)`.
///
/// Erased through a monomorphised trampoline rather than by transmuting a `&dyn` fat
/// pointer into two words — the trampoline is a plain function pointer and makes no
/// assumption about trait-object layout.
#[derive(Clone, Copy)]
struct Job {
    data: *const (),
    call: unsafe fn(*const (), usize, usize),
}

unsafe fn trampoline<F: Fn(usize, usize) + Sync>(p: *const (), w: usize, n: usize) {
    (*(p as *const F))(w, n)
}

/// How long a worker spins on the epoch before parking on the condvar.
///
/// # Why spin at all
///
/// A decode step is ~160 fork–joins (Q/K/V, O, gate/up and down in each of 32
/// layers, attention, the head), each a few tens of microseconds of work. Parking
/// every worker on a condvar between them made every fork–join pay a kernel wake-up
/// — measured as the layer matmuls sustaining 10 GB/s while the one large matmul
/// (the 49 152-row head) reached 18 GB/s on the same kernels. Workers now spin for a
/// short window first, so back-to-back matmuls within a token never sleep, and park
/// only when the session goes quiet (between turns), so an idle engine costs no CPU.
///
/// Spinning is also what makes an oversubscribed machine worse: four sessions each
/// spinning four workers on four cores starve one another (the throughput test
/// failed only when the suite ran its tests in parallel). So a waiter spins with a
/// pause instruction for `SPIN`, then yields its core to anything runnable until
/// `YIELD`, and only then parks.
///
/// The default windows and their measurements are in `options.rs` (`SPIN_DEFAULT_US`).
///
/// The spin and yield windows. `PEREGRINE_SPIN_US` / `PEREGRINE_YIELD_US`
/// override them (0 and 0 park at once, which is the original condvar pool), so the
/// trade-off can be measured on a given machine instead of assumed.
fn windows() -> (Duration, Duration) {
    use std::sync::OnceLock;
    static W: OnceLock<(Duration, Duration)> = OnceLock::new();
    *W.get_or_init(|| {
        let o = crate::options::get();
        (
            Duration::from_micros(o.spin_us),
            Duration::from_micros(o.yield_us),
        )
    })
}

/// Wait until `done()` holds: spin, then yield, then (if `park` is given) block.
#[inline]
fn backoff(t0: Instant, spins: &mut u32) -> Phase {
    *spins = spins.wrapping_add(1);
    if !spins.is_multiple_of(64) {
        std::hint::spin_loop();
        return Phase::Spin;
    }
    let e = t0.elapsed();
    let (spin, yld) = windows();
    if e < spin {
        std::hint::spin_loop();
        Phase::Spin
    } else if e < yld {
        std::thread::yield_now();
        Phase::Yield
    } else {
        Phase::Park
    }
}

#[derive(PartialEq)]
enum Phase {
    Spin,
    Yield,
    Park,
}

#[repr(align(64))]
struct Aligned<T>(T);

struct Inner {
    /// Bumped once per `run`; a worker runs the job when it sees a new value. Workers
    /// compare epochs rather than read a flag, so a worker that was slow to notice a
    /// job cannot run it twice or miss the next one.
    epoch: Aligned<AtomicU64>,
    /// Written by `run` before the epoch is published (Release) and read by workers
    /// after they observe it (Acquire).
    job: UnsafeCell<Option<Job>>,
    /// Workers still running the current job, on its own cache line so finishing
    /// workers do not invalidate `epoch` and `job` for workers still waking up.
    remaining: Aligned<AtomicUsize>,
    shutdown: AtomicBool,
    /// Set when a job panicked on a worker. The worker still counts itself done —
    /// otherwise the caller would spin forever — and `run` re-raises on its own
    /// thread, where the session's `catch_unwind` turns it into an error status.
    poisoned: AtomicBool,
    /// Non-zero when any worker is parked on `wake`, and true when the caller is
    /// parked on `done_cv`. Updated under the corresponding mutex with `SeqCst`
    /// ordering before re-checking the condition, so the hot spinning path takes
    /// neither mutex when nobody is asleep.
    sleepers: AtomicUsize,
    caller_sleeping: AtomicBool,
    /// Parking for idle workers. `park` is only touched under the mutex, which is
    /// what makes "publish then notify if anyone sleeps" race-free.
    park: Mutex<usize>,
    wake: Condvar,
    /// The caller sleeps here once its spin window has passed, and the last worker
    /// to finish wakes it. Yielding in a loop instead was measured to *lose* to the
    /// condvar pool under load: on macOS a yielding thread keeps competing with the
    /// very worker it is waiting for.
    done_mu: Mutex<()>,
    done_cv: Condvar,
    /// Fixed for the pool's lifetime. Held here rather than derived from the job
    /// count: `remaining` decrements as workers finish, so a worker that read the
    /// width late would be told there were fewer workers than there are and would
    /// compute a share overlapping someone else's.
    n: usize,
}

// SAFETY: `job` is written only by the thread inside `run`, before it publishes a new
// epoch with Release ordering and while no worker is running a job (the previous
// `run` waited for `remaining == 0`); workers read it only after an Acquire load of
// the new epoch. The pointer it holds is valid until `run` returns, which is after
// every worker has finished.
unsafe impl Sync for Inner {}
unsafe impl Send for Inner {}

/// Pin a pool thread to a physical core when `PEREGRINE_AFFINITY=1`; a no-op otherwise
/// and on platforms without `sched_setaffinity`.
///
/// Worker `w` takes core `w % cores` and, once the pool is wider than the machine's core count,
/// the `w / cores`-th logical CPU of that core — so a pool as wide as the physical cores puts one
/// worker on each core and never two on one core's siblings, and a wider pool fills the siblings
/// in a fixed order instead of leaving it to the scheduler. A pool wider than cores × threads per
/// core wraps, sharing the primary threads.
///
/// The caller is worker 0 and is pinned too, which is the point: leaving it free lets the OS put
/// it on a core that a worker already owns.
fn pin_worker(w: usize) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if !crate::options::get().affinity {
            return;
        }
        let Some(map) = physical_cpu_map() else {
            return;
        };
        let core = &map[w % map.len()];
        let cpu = core.get(w / map.len()).copied().unwrap_or(core[0]);
        // sched_setaffinity(0, ...) is the calling thread only, so a worker pins itself.
        const CPUSET_BYTES: usize = 128; // 1024 CPUs, the glibc cpu_set_t
        if cpu >= CPUSET_BYTES * 8 {
            return;
        }
        let mut mask = [0u64; CPUSET_BYTES / 8];
        mask[cpu / 64] |= 1u64 << (cpu % 64);
        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
        }
        // SAFETY: a libc call that only sets the calling thread's CPU mask; the mask
        // is a live array of `CPUSET_BYTES` bytes for the duration of the call.
        unsafe {
            sched_setaffinity(0, CPUSET_BYTES, mask.as_ptr());
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = w;
    }
}

/// The logical CPUs of every physical core, in the order `/proc/cpuinfo` lists them:
/// `[[0, 12], [1, 13], ...]` on a two-way-SMT machine. `None` when the topology is unavailable.
pub fn physical_cpu_map() -> Option<&'static Vec<Vec<usize>>> {
    static MAP: std::sync::OnceLock<Option<Vec<Vec<usize>>>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let mut order: Vec<(String, String)> = Vec::new();
        let mut cpus: Vec<Vec<usize>> = Vec::new();
        let (mut pkg, mut core, mut cpu) = (None::<String>, None::<String>, None::<usize>);
        for line in info.lines().chain(std::iter::once("")) {
            if line.trim().is_empty() {
                if let (Some(p), Some(c), Some(u)) = (pkg.take(), core.take(), cpu.take()) {
                    let key = (p, c);
                    match order.iter().position(|k| *k == key) {
                        Some(i) => cpus[i].push(u),
                        None => {
                            order.push(key);
                            cpus.push(vec![u]);
                        }
                    }
                }
                continue;
            }
            let mut kv = line.splitn(2, ':');
            let (k, v) = (
                kv.next().unwrap_or("").trim(),
                kv.next().unwrap_or("").trim().to_string(),
            );
            match k {
                "physical id" => pkg = Some(v),
                "core id" => core = Some(v),
                "processor" => cpu = v.parse().ok(),
                _ => {}
            }
        }
        (!cpus.is_empty()).then_some(cpus)
    })
    .as_ref()
}

pub struct Pool {
    n: usize,
    inner: Arc<Inner>,
    handles: Vec<JoinHandle<()>>,
}

/// Ask the scheduler to treat the current thread as work a user is waiting on.
///
/// On macOS a thread's QoS class decides how it competes with everything else on
/// the machine. The default for a GUI app's threads is fine while the window is in
/// front; when it is not, the system demotes the process (App Nap) and its threads
/// ran at priority 4 against 31 for a terminal process. A decode step is about 130
/// fork-joins, each waiting on its slowest worker, so one demoted worker
/// behind a busy `mediaanalysisd` made the app 2.5x slower than the same engine
/// run from a shell. `USER_INITIATED` is the class Apple documents for exactly
/// this: work started by the user whose result they are waiting for.
/// Elsewhere this is a no-op; Linux and Windows do not demote a backgrounded app.
pub fn raise_priority() {
    #[cfg(target_os = "macos")]
    {
        const QOS_CLASS_USER_INITIATED: u32 = 0x19;
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: a libSystem call that only changes the calling thread's own
        // scheduling class; it takes no pointers. A failure leaves the class as it was.
        unsafe {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
        }
    }
}

impl Pool {
    pub fn new(n: usize) -> Pool {
        let n = n.max(1);
        // Worker 0 is the calling thread, so it is raised along with the others.
        raise_priority();
        pin_worker(0);
        let inner = Arc::new(Inner {
            epoch: Aligned(AtomicU64::new(0)),
            job: UnsafeCell::new(None),
            remaining: Aligned(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
            poisoned: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            caller_sleeping: AtomicBool::new(false),
            park: Mutex::new(0),
            wake: Condvar::new(),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            n,
        });
        let mut handles = Vec::with_capacity(n - 1);
        // Worker 0 is the calling thread, so only n-1 are spawned. That keeps the
        // caller busy instead of blocked, and makes `n == 1` allocate nothing.
        for w in 1..n {
            let inner = Arc::clone(&inner);
            handles.push(std::thread::spawn(move || {
                raise_priority();
                pin_worker(w);
                let mut seen = 0u64;
                loop {
                    // Spin, then park.
                    let t0 = Instant::now();
                    let mut spins = 0u32;
                    loop {
                        if inner.epoch.0.load(Ordering::Acquire) != seen
                            || inner.shutdown.load(Ordering::Acquire)
                        {
                            break;
                        }
                        if backoff(t0, &mut spins) == Phase::Park {
                            let mut g = inner.park.lock().unwrap_or_else(|e| e.into_inner());
                            *g += 1;
                            inner.sleepers.store(*g, Ordering::SeqCst);
                            while inner.epoch.0.load(Ordering::SeqCst) == seen
                                && !inner.shutdown.load(Ordering::SeqCst)
                            {
                                g = inner.wake.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                            *g -= 1;
                            inner.sleepers.store(*g, Ordering::SeqCst);
                            break;
                        }
                    }
                    if inner.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    seen = inner.epoch.0.load(Ordering::Acquire);
                    // SAFETY: see the `Sync` impl — published before the epoch.
                    let job = unsafe { *inner.job.get() };
                    if let Some(j) = job {
                        // SAFETY: `j.data` points at the closure passed to `run`,
                        // which spins until `remaining` reaches zero — so the closure
                        // is still alive here.
                        let ok =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                                (j.call)(j.data, w, inner.n)
                            }));
                        if ok.is_err() {
                            inner.poisoned.store(true, Ordering::Release);
                        }
                    }
                    if inner.remaining.0.fetch_sub(1, Ordering::SeqCst) == 1
                        && inner.caller_sleeping.load(Ordering::SeqCst)
                    {
                        // Last one out: wake the caller if it went to sleep. Taking the
                        // lock orders this after the caller's check-then-wait.
                        let _g = inner.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                        inner.done_cv.notify_one();
                    }
                }
            }));
        }
        Pool { n, inner, handles }
    }

    pub fn width(&self) -> usize {
        self.n
    }

    /// Run `f(worker, n)` on every worker and return once all have finished.
    ///
    /// A panic in any share — the caller's or a worker's — is re-raised on the
    /// caller only after every worker has finished with `f`: `f` and whatever it
    /// borrows live on the caller's stack, so unwinding earlier would free them under
    /// the workers (and leave `remaining` counting into the next job).
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        #[cfg(any(debug_assertions, peregrine_check_disjoint, feature = "check-disjoint"))]
        crate::blocks::par::bump_epoch();
        if self.n == 1 {
            f(0, 1);
            return;
        }
        let job = Job {
            data: &f as *const F as *const (),
            call: trampoline::<F>,
        };
        // SAFETY: no worker is running a job (the previous call waited for
        // `remaining == 0`), and none reads `job` until it sees the new epoch.
        unsafe { *self.inner.job.get() = Some(job) };
        self.inner.remaining.0.store(self.n - 1, Ordering::Release);
        self.inner.epoch.0.fetch_add(1, Ordering::SeqCst);
        if self.inner.sleepers.load(Ordering::SeqCst) > 0 {
            let g = self.inner.park.lock().unwrap_or_else(|e| e.into_inner());
            if *g > 0 {
                self.inner.wake.notify_all();
            }
        }
        // The caller takes share 0 rather than blocking immediately.
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0, self.n)));
        // How long the caller then waits for the last worker. `PEREGRINE_PROF2` reports
        // it as "barrier wait"; it overlaps the matmul wall and is never added to it.
        let wait_t0 = crate::prof::enabled().then(Instant::now);
        // Spin for the stragglers: the remaining work is microseconds, and sleeping
        // here would hand the wake-up latency straight back.
        let (t0, mut spins) = (Instant::now(), 0u32);
        let (spin, _) = windows();
        while self.inner.remaining.0.load(Ordering::Acquire) > 0 {
            if t0.elapsed() < spin {
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                continue;
            }
            let mut g = self.inner.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.inner.caller_sleeping.store(true, Ordering::SeqCst);
            while self.inner.remaining.0.load(Ordering::SeqCst) > 0 {
                g = self
                    .inner
                    .done_cv
                    .wait(g)
                    .unwrap_or_else(|e| e.into_inner());
            }
            self.inner.caller_sleeping.store(false, Ordering::SeqCst);
        }
        let _ = spins;
        if let Some(t) = wait_t0 {
            crate::prof::add(crate::prof::Slot::Wait, t.elapsed().as_nanos() as u64);
        }
        crate::blocks::par::bump_epoch();
        let poisoned = self.inner.poisoned.swap(false, Ordering::AcqRel);
        if let Err(p) = mine {
            std::panic::resume_unwind(p);
        }
        if poisoned {
            panic!("a pool worker panicked while running a job");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Release);
        {
            let _g = self.inner.park.lock().unwrap_or_else(|e| e.into_inner());
            self.inner.wake.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Contiguous share of `total` items belonging to worker `w` of `n`.
///
/// Balanced to within one item, and every index belongs to exactly one worker —
/// which is the precondition the disjoint writes in `matmul` rely on.
#[inline]
/// physical cores (distinct (package, core id) pairs in /proc/cpuinfo), when the OS says.
///
/// Linux on aarch64 does not print `physical id`/`core id` in `/proc/cpuinfo` (S2.8), so a host
/// that names neither falls back to the CPUs this process may actually run on. On the ARM
/// machines this was written for there is no SMT, so that number is the physical core count too;
/// the fallback also honours a `taskset` mask, which is what the benchmark's affinity runs need.
pub fn physical_cores() -> Option<usize> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut seen = std::collections::HashSet::new();
    let (mut pkg, mut core) = (None::<String>, None::<String>);
    for line in info.lines().chain(std::iter::once("")) {
        if line.trim().is_empty() {
            if let (Some(p), Some(c)) = (pkg.take(), core.take()) {
                seen.insert((p, c));
            }
            continue;
        }
        let mut kv = line.splitn(2, ':');
        let (k, v) = (
            kv.next().unwrap_or("").trim(),
            kv.next().unwrap_or("").trim().to_string(),
        );
        match k {
            "physical id" => pkg = Some(v),
            "core id" => core = Some(v),
            _ => {}
        }
    }
    if seen.is_empty() {
        return std::thread::available_parallelism().ok().map(|n| n.get());
    }
    Some(seen.len())
}

/// the pool for one-row steps (single-user decode), when it should be narrower than the main one.
///
/// A one-row step is bound by memory, and workers beyond the physical cores spin on SMT siblings of the cores doing
/// the work, taking their cycles: measured on the 9B (Ryzen AI 9 HX 370), one user decodes at 24.0-24.5 tok/s with
/// a 12-thread pool against 21.6-22.6 with 16, while ten users run faster with 16. Two pools, so the idle one parks
/// (after its spin window) instead of spinning beside the other. `PEREGRINE_DECODE_THREADS` sets the width
/// (default: the physical cores); `None` when it would not be narrower than `threads`.
pub fn narrow_pool(threads: usize) -> Option<Pool> {
    let want = crate::options::get()
        .decode_threads
        .or_else(physical_cores)?;
    (want < threads).then(|| Pool::new(want))
}

pub fn share(total: usize, w: usize, n: usize) -> (usize, usize) {
    let lo = total * w / n;
    let hi = total * (w + 1) / n;
    (lo, hi)
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_caller_panic_waits_for_the_workers_and_the_pool_survives() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = Pool::new(4);
        let touched = AtomicUsize::new(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(|w, _| {
                if w == 0 {
                    panic!("caller share");
                }
                // Workers outlive the caller's panic; their captured state must too.
                std::thread::sleep(Duration::from_millis(5));
                touched.fetch_add(1, Ordering::SeqCst);
            })
        }));
        assert!(r.is_err(), "the caller's panic was swallowed");
        assert_eq!(
            touched.load(Ordering::SeqCst),
            3,
            "run returned before the workers finished"
        );
        // The next job starts from a clean count.
        let n = AtomicUsize::new(0);
        pool.run(|_, _| {
            n.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(n.load(Ordering::SeqCst), 4);
    }
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn the_cpu_map_groups_the_smt_siblings() {
        let Some(map) = physical_cpu_map() else {
            return; // no /proc/cpuinfo topology here
        };
        assert!(!map.is_empty());
        assert_eq!(
            Some(map.len()),
            physical_cores(),
            "the map and the core count must agree"
        );
        let flat: Vec<usize> = map.iter().flatten().copied().collect();
        let mut unique = flat.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(
            flat.len(),
            unique.len(),
            "a logical CPU is listed under two cores"
        );
        assert!(map.iter().all(|core| !core.is_empty()));
    }

    #[test]
    fn shares_partition_exactly_and_evenly() {
        for total in [0usize, 1, 7, 960, 2560, 49152] {
            for n in 1..=8 {
                let mut covered = vec![0u8; total];
                let mut sizes = Vec::new();
                for w in 0..n {
                    let (lo, hi) = share(total, w, n);
                    assert!(lo <= hi && hi <= total);
                    sizes.push(hi - lo);
                    for c in covered.iter_mut().take(hi).skip(lo) {
                        *c += 1;
                    }
                }
                assert!(
                    covered.iter().all(|&c| c == 1),
                    "total={total} n={n}: not a partition"
                );
                let (min, max) = (
                    sizes.iter().min().copied().unwrap(),
                    sizes.iter().max().copied().unwrap(),
                );
                assert!(max - min <= 1, "total={total} n={n}: unbalanced {sizes:?}");
            }
        }
    }

    #[test]
    fn every_worker_runs_exactly_once_per_call() {
        for n in [1usize, 2, 4, 8] {
            let p = Pool::new(n);
            assert_eq!(p.width(), n);
            for _ in 0..50 {
                let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                p.run(|w, nw| {
                    assert_eq!(nw, n, "worker told the wrong width");
                    hits[w].fetch_add(1, Ordering::SeqCst);
                });
                for (w, h) in hits.iter().enumerate() {
                    assert_eq!(h.load(Ordering::SeqCst), 1, "n={n} worker {w}");
                }
            }
        }
    }

    /// The property the raw-pointer writes in `matmul` depend on: workers only ever
    /// touch their own share, so concurrent writes never overlap.
    #[test]
    fn disjoint_shares_allow_concurrent_writes() {
        let n = 4;
        let p = Pool::new(n);
        let total = 10_000usize;
        let out: Vec<AtomicUsize> = (0..total).map(|_| AtomicUsize::new(0)).collect();
        p.run(|w, nw| {
            let (lo, hi) = share(total, w, nw);
            for (i, o) in out.iter().enumerate().take(hi).skip(lo) {
                o.store(i + 1, Ordering::Relaxed);
            }
        });
        for (i, o) in out.iter().enumerate() {
            assert_eq!(o.load(Ordering::Relaxed), i + 1);
        }
    }

    /// A panic on a spawned worker must surface on the caller, not hang it.
    #[test]
    fn a_worker_panic_is_raised_on_the_caller_and_the_pool_survives() {
        let p = Pool::new(3);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            p.run(|w, _| {
                if w == 2 {
                    panic!("boom");
                }
            })
        }));
        assert!(r.is_err(), "the worker's panic must reach the caller");
        let c = AtomicUsize::new(0);
        p.run(|_, _| {
            c.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(
            c.load(Ordering::Relaxed),
            3,
            "the pool must still work afterwards"
        );
    }

    /// Workers park after the spin window and must still wake for the next job —
    /// the lost-wake-up case the publish-then-notify-under-the-lock order exists for.
    #[test]
    fn parked_workers_wake_for_the_next_job() {
        let p = Pool::new(4);
        for _ in 0..5 {
            std::thread::sleep(Duration::from_millis(3)); // well past SPIN: all parked
            let c = AtomicUsize::new(0);
            p.run(|_, _| {
                c.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(c.load(Ordering::Relaxed), 4);
        }
    }

    #[test]
    fn a_pool_can_be_reused_and_dropped_cleanly() {
        let p = Pool::new(4);
        let c = AtomicUsize::new(0);
        for _ in 0..1000 {
            p.run(|_, _| {
                c.fetch_add(1, Ordering::Relaxed);
            });
        }
        assert_eq!(c.load(Ordering::Relaxed), 4000);
        drop(p); // must join every worker rather than hang
    }
}
