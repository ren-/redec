//! Threads for decompiling whole programs. Decompiling recurses deeply on large
//! functions, and a rayon worker that waits for others starts more of them on
//! top of its own stack. Here each thread runs one function at a time, on a
//! stack with room for the largest.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Reserved address space; memory is used only as deep as a function goes.
pub const STACK: usize = 64 << 20;

/// Run `f` on a thread with a large stack.
pub fn deep<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    thread::scope(|s| {
        let t = thread::Builder::new().stack_size(STACK).spawn_scoped(s, f).expect("start a thread");
        t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

/// `f` of every item, in the order of the items. Items are handed out one at a
/// time, because the largest functions sit side by side.
pub fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(x) = items.get(i) else { return done };
            done.push((i, f(x)));
        }
    };
    let threads = rayon::current_num_threads().min(items.len());
    let mut out: Vec<Option<R>> = items.iter().map(|_| None).collect();
    thread::scope(|s| {
        let ts: Vec<_> = (0..threads)
            .map(|_| thread::Builder::new().stack_size(STACK).spawn_scoped(s, work).expect("start a thread"))
            .collect();
        for t in ts {
            for (i, r) in t.join().unwrap_or_else(|e| std::panic::resume_unwind(e)) {
                out[i] = Some(r);
            }
        }
    });
    out.into_iter().map(|r| r.expect("every item was handed out")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// About `n` * 1 KB of stack.
    fn dig(n: usize) -> usize {
        let pad = std::hint::black_box([n as u8; 1024]);
        if n == 0 { 0 } else { dig(n - 1) + 1 + (pad[0] as usize & 0) }
    }

    #[test]
    fn map_keeps_order_and_has_room_for_deep_items() {
        let items: Vec<usize> = (0..200).map(|i| if i % 5 == 0 { 8000 } else { i }).collect();
        assert_eq!(map(&items, |&n| dig(n)), items);
        assert!(map(&[] as &[usize], |&n| n).is_empty());
        assert_eq!(deep(|| dig(8000)), 8000);
    }
}
