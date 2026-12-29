// SPDX-License-Identifier: Apache-2.0
//! Where each card's thread stands. Only that thread publishes. A report
//! never waits for a suspended publisher, even halfway through a line.
use std::{
    cell::OnceCell,
    fmt::{self, Write},
    sync::{Arc, OnceLock, Weak, atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::{Acquire, Release, Relaxed}}},
    time::Instant,
};

const LINES: usize = 4096;
const DEPTH: usize = 8;

struct Place {
    next: OnceLock<Arc<Place>>,
    card: u32,
    start: Instant,
    version: AtomicUsize,
    depth: AtomicUsize,
    calls: [Call; DEPTH],
    left: Call,
    lines: OnceLock<Weak<Trace>>,
}

#[derive(Default)]
struct Call {
    name: Text<96>,
    since: AtomicU64,
}

impl Call {
    fn set(&self, name: &str, start: Instant) {
        self.name.put(format_args!("{name}"));
        self.since.store(start.elapsed().as_nanos() as u64, Release);
    }
}

// The publisher marks a change before writing, then publishes its end.
// If a reader sees even one byte of a later update, its final version
// load must see at least that update's mark. Never spin on an odd version.
struct Text<const N: usize> {
    bytes: [AtomicU8; N],
    len: AtomicUsize,
}

impl<const N: usize> Default for Text<N> {
    fn default() -> Self {
        Self { bytes: [const { AtomicU8::new(0) }; N], len: 0.into() }
    }
}

impl<const N: usize> Text<N> {
    fn put(&self, args: fmt::Arguments<'_>) {
        let mut writer = TextWriter(&self.bytes);
        let len = if writer.write_fmt(args).is_err() { N + 1 } else { N - writer.0.len() };
        self.len.store(len, Release);
    }

    fn get(&self) -> String {
        let n = self.len.load(Acquire);
        let bytes: Vec<_> = self.bytes[..n.min(N)].iter().map(|b| b.load(Acquire)).collect();
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if n > N { text.push_str(" [truncated]"); }
        text
    }
}

struct TextWriter<'a>(&'a [AtomicU8]);

impl Write for TextWriter<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let n = s.len().min(self.0.len());
        let (here, rest) = self.0.split_at(n);
        for (byte, value) in here.iter().zip(s.bytes()) { byte.store(value, Release); }
        self.0 = rest;
        if n == s.len() { Ok(()) } else { Err(fmt::Error) }
    }
}

#[derive(Default)]
struct Line {
    number: AtomicUsize,
    text: Text<512>,
}

struct Trace {
    lines: Box<[Line]>,
    count: AtomicUsize,
}

impl Trace {
    fn new(n: usize) -> Self {
        Self { lines: (0..n).map(|_| Line::default()).collect(), count: 0.into() }
    }

    fn keep(&self, args: fmt::Arguments<'_>) {
        let n = self.count.load(Relaxed);
        let line = &self.lines[n % self.lines.len()];
        line.number.store(0, Release);
        line.text.put(args);
        line.number.store(n + 1, Release);
        self.count.store(n + 1, Release);
    }

    fn last(&self, limit: usize) -> String {
        let end = self.count.load(Acquire);
        let mut text = String::new();
        let first = end.saturating_sub(self.lines.len().min(limit));
        if first > 0 { writeln!(text, "{first} earlier trace lines omitted").unwrap(); }
        for i in first..end {
            let line = &self.lines[i % self.lines.len()];
            let number = line.number.load(Acquire);
            let words = line.text.get();
            if number == i + 1 && line.number.load(Acquire) == number {
                writeln!(text, "{words}").unwrap();
            } else {
                writeln!(text, "trace line {} changing", i + 1).unwrap();
            }
        }
        text
    }
}

static ALL: OnceLock<Arc<Place>> = OnceLock::new();
thread_local! {
    static MINE: OnceCell<Arc<Place>> = const { OnceCell::new() };
    static TRACE: OnceCell<Arc<Trace>> = const { OnceCell::new() };
}

/// This thread drives one card from now on.
pub fn drives(card: u32) {
    let place = Arc::new(Place {
        next: OnceLock::new(), card, start: Instant::now(), version: 0.into(), depth: 0.into(),
        calls: Default::default(), left: Call::default(), lines: OnceLock::new(),
    });
    place.left.set("nothing", place.start);
    let mut link = &ALL;
    while link.set(place.clone()).is_err() {
        link = &link.get().unwrap().next;
    }
    MINE.with(|mine| assert!(mine.set(place).is_ok(), "a thread drives one card"));
    if std::env::var_os("HONEYPOT_TRACE_LINE").is_some() || std::env::var_os("HONEYPOT_TRACE_STAGED").is_some() {
        expect_lines(1 << 16);
    }
}

/// A thread that drives no card just does the work.
pub fn inside<R>(what: &'static str, work: impl FnOnce() -> R) -> R {
    MINE.with(|mine| {
        let Some(place) = mine.get() else { return work() };
        let depth = place.depth.load(Relaxed);
        let mark = place.version.load(Relaxed);
        place.version.store(mark + 1, Release);
        if let Some(call) = place.calls.get(depth) { call.set(what, place.start); }
        place.depth.store(depth + 1, Release);
        place.version.store(mark + 2, Release);
        let result = work();
        let mark = place.version.load(Relaxed);
        place.version.store(mark + 1, Release);
        place.left.set(what, place.start);
        place.depth.store(depth, Release);
        place.version.store(mark + 2, Release);
        result
    })
}

/// Reserve once before serving. The registry outlives the large trace.
pub fn expect_lines(n: usize) {
    TRACE.with(|trace| {
        trace.get_or_init(|| {
            assert!(n > 0);
            let lines = Arc::new(Trace::new(n));
            MINE.with(|mine| assert!(mine.get().unwrap().lines.set(Arc::downgrade(&lines)).is_ok()));
            lines
        });
    });
}

pub fn record(args: fmt::Arguments<'_>) {
    TRACE.with(|trace| match trace.get() {
        Some(lines) => lines.keep(args),
        None => MINE.with(|mine| {
            assert!(mine.get().is_none(), "reserve the trace before serving");
            eprintln!("{args}");
        }),
    });
}

/// The parent writes the trace after joining the card's thread.
pub(super) fn finish() -> impl FnOnce() {
    let lines = TRACE.with(|trace| trace.get().cloned());
    move || if let Some(lines) = lines {
        eprint!("{}", lines.last(usize::MAX));
    }
}

fn report(one: impl Fn(&Place) -> String) -> String {
    let mut text = String::new();
    let mut next = ALL.get();
    while let Some(place) = next {
        text.push_str(&one(place));
        next = place.next.get();
    }
    text
}

pub fn all() -> String {
    report(said)
}

pub fn kept() -> String {
    report(|p| p.lines.get().and_then(Weak::upgrade).map_or_else(String::new, |lines| lines.last(LINES)))
}

fn said(place: &Place) -> String {
    let version = place.version.load(Acquire);
    let at = place.start.elapsed().as_nanos() as u64;
    let ms = |call: &Call| at.saturating_sub(call.since.load(Acquire)) as f64 / 1e6;
    let mut text = format!("card {}'s thread: ", place.card);
    let depth = place.depth.load(Acquire);
    if depth == 0 {
        write!(text, "in nothing, out of {} {:.3} ms ago", place.left.name.get(), ms(&place.left)).unwrap();
    }
    for (n, call) in place.calls.iter().take(depth).enumerate() {
        write!(text, "{}in {} for {:.3} ms", if n > 0 { ", " } else { "" }, call.name.get(), ms(call)).unwrap();
    }
    if depth > DEPTH { text.push_str(", deeper calls omitted"); }
    if version % 2 == 1 || version != place.version.load(Acquire) {
        return format!("card {}'s thread: changing calls\n", place.card);
    }
    text.push('\n');
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stalled_trace_cannot_hold_up_the_report() {
        std::thread::spawn(|| {
            drives(703);
            expect_lines(1);
            inside("last launch", || ());
            let (send, recv) = std::sync::mpsc::channel();
            MINE.with(|mine| {
                let place = mine.get().unwrap();
                let trace = place.lines.get().unwrap().upgrade().unwrap();
                trace.keep(format_args!("old line"));
                trace.lines[0].number.store(0, Release);
                std::thread::spawn(move || send.send((all(), kept())).unwrap());
                let (report, lines) = recv.recv_timeout(std::time::Duration::from_secs(1)).expect("report waited on card");
                assert!(lines.contains("trace line 1 changing"));
                assert!(report.contains("card 703's thread: in nothing, out of last launch"));
                place.version.store(3, Release);
                assert!(all().contains("card 703's thread: changing calls"));
            });
        }).join().unwrap();
    }

    #[test]
    fn a_full_trace_keeps_the_latest_lines_in_order() {
        std::thread::spawn(|| {
            let trace = Trace::new(2);
            for n in 1..=3 { trace.keep(format_args!("trace-704-{n}")); }
            let text = trace.last(LINES);
            assert!(!text.contains("trace-704-1"));
            assert!(text.contains("trace-704-2\ntrace-704-3\n"));
        }).join().unwrap();
    }

    /// Two cards' threads: one waits inside a launch, the other has come out of a call.
    #[test]
    fn a_thread_that_waits_is_named_with_what_it_waits_in() {
        let (told, wait) = std::sync::mpsc::channel::<()>();
        let (stands, seen) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let ready = stands.clone();
            scope.spawn(move || {
                drives(701);
                expect_lines(1);
                record(format_args!("a line of 701"));
                inside("a launch", || inside("a full queue", || {
                    ready.send(()).unwrap();
                    wait.recv().unwrap()
                }));
            });
            scope.spawn(move || {
                drives(702);
                assert_eq!(inside("a call", || 7), 7);
                stands.send(()).unwrap();
            });
            seen.recv().unwrap();
            seen.recv().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            let (text, lines) = (all(), kept());
            told.send(()).unwrap();
            let of = |card: u32| text.lines().find(|l| l.starts_with(&format!("card {card}'s thread: "))).unwrap().to_owned();
            let ms = |text: &str| text.split(" for ").nth(1).unwrap().split(' ').next().unwrap().parse::<f64>().unwrap();
            let waits = of(701);
            let parts: Vec<_> = waits.split(", ").collect();
            assert!(parts.len() == 2 && parts[0].contains("in a launch for ") && parts[1].starts_with("in a full queue for "), "{waits}");
            assert!(ms(parts[0]) >= ms(parts[1]) && ms(parts[1]) >= 20.0, "{waits}");
            assert!(of(702).contains("in nothing, out of a call "), "{text}");
            assert_eq!(lines.matches("a line of 701\n").count(), 1);
        });
    }

    #[test]
    fn a_thread_without_a_card_is_not_told_of() {
        assert_eq!(inside("something", || 3), 3);
        assert!(!all().contains("something"));
    }
}
