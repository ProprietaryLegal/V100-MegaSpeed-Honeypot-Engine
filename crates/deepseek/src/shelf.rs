// SPDX-License-Identifier: Apache-2.0
//! The host tables' rows for a prompt's pass: gathered once for the four cards of the first board, and where it is known which pass comes next, before its order.
//!
//! A full chunk needs 98,208 rows of each table, from anywhere in 100 GB. MEASURED, 2026-12-29, one chat that writes beside a read of 128,000 words: each of the four cards gathered
//! the same rows for itself, 12 to 16 ms with three threads, and only once it had the order. With a round of writing before every piece of the read that is too late: the piece that
//! begins a chunk and the one that ends it took 37 and 38 ms in place of 14. The threads for that began and ended with every pass, and waited 2 to 4 ms for each other's place in the
//! process's memory map: now the same ones wait for the next job.

use crate::Table;
use crate::sight::FILLER;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use units::Word;

/// So many words' rows a thread takes on at a time.
const PIECE: usize = 128;
/// So many passes' rows are kept, 26 MB each for a full chunk. A shared run has up to three on their way, and one card may be some orders behind another. A pass whose rows have made
/// room for others is gathered again.
pub(crate) const KEPT: usize = 6;

/// The rows of one table for `words[from..from + rows]`. Every order of a prompt has the same words, not a copy of them.
#[derive(Clone)]
pub struct Wanted {
    pub table: Table,
    pub words: Arc<[Word]>,
    pub from: usize,
    pub rows: usize,
}

impl PartialEq for Wanted {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.words, &other.words) && (self.table, self.from, self.rows) == (other.table, other.from, other.rows)
    }
}

impl std::fmt::Debug for Wanted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} for words {}..{} of {}", self.table, self.from, self.from + self.rows, self.words.len())
    }
}

impl Wanted {
    /// The three words in front of `at`. A prompt begins behind three of the filler.
    pub fn past(&self, at: usize) -> [Word; 3] {
        let (mut past, n) = ([FILLER; 3], at.min(3));
        past[3 - n..].copy_from_slice(&self.words[at - n..at]);
        past
    }
}

/// Gathers the rows of `words[from..to]`, one thread's work.
pub type Gather<'a> = dyn Fn(&Wanted, std::ops::Range<usize>, &mut [u8]) + Sync + 'a;

pub struct Job {
    of: Wanted,
    /// Bytes of a word's rows.
    each: usize,
    rooms: Vec<Mutex<Vec<u8>>>,
    next: AtomicUsize,
    done: Mutex<usize>,
    all: Condvar,
}

impl Job {
    fn piece(&self, n: usize) -> std::ops::Range<usize> {
        let end = self.of.from + self.of.rows;
        self.of.from + n * PIECE..end.min(self.of.from + (n + 1) * PIECE)
    }

    /// Takes on what nobody has yet, until nothing is left. A thread that dies here ends the program (watch), so nobody waits for its piece in vain.
    pub fn help(&self, gather: &Gather) {
        loop {
            let n = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(room) = self.rooms.get(n) else { return };
            let words = self.piece(n);
            let mut room = room.lock().expect("whoever gathers does not panic");
            room.resize(words.len() * self.each, 0);
            gather(&self.of, words, &mut room);
            drop(room);
            let mut done = self.done.lock().expect("a count");
            *done += 1;
            if *done == self.rooms.len() {
                self.all.notify_all();
            }
        }
    }

    /// Helps, waits for what others have taken on, and copies it all.
    fn give(&self, gather: &Gather, into: &mut [u8]) {
        assert_eq!(into.len(), self.of.rows * self.each, "a letter with room for other rows");
        self.help(gather);
        let done = self.done.lock().expect("a count");
        drop(self.all.wait_while(done, |done| *done < self.rooms.len()).expect("a count"));
        for (room, into) in self.rooms.iter().zip(into.chunks_mut(PIECE * self.each)) {
            into.copy_from_slice(&room.lock().expect("whoever gathers does not panic"));
        }
    }
}

/// The helpers of a shelf wait here for a job. They end when the shelf is gone.
#[derive(Clone)]
pub struct Bell(Arc<Mutex<Receiver<Arc<Job>>>>);

impl Bell {
    pub fn wait(&self) -> Option<Arc<Job>> {
        self.0.lock().expect("a line of helpers").recv().ok()
    }
}

pub struct Shelf {
    jobs: Mutex<VecDeque<Arc<Job>>>,
    helpers: usize,
    call: Sender<Arc<Job>>,
}

impl Shelf {
    /// Every new job rings the bell for so many helpers. With none, whoever comes for the rows does all of it.
    pub fn new(helpers: usize) -> (Self, Bell) {
        let (call, bell) = channel();
        (Self { jobs: Mutex::default(), helpers, call }, Bell(Arc::new(Mutex::new(bell))))
    }

    /// The job for these rows. A new one is begun.
    pub fn job(&self, of: &Wanted, each: usize) -> Arc<Job> {
        let mut jobs = self.jobs.lock().expect("a list of jobs");
        if let Some(job) = jobs.iter().find(|job| job.of == *of) {
            return job.clone();
        }
        let n = of.rows.div_ceil(PIECE);
        // The memory of the oldest one serves again, unless somebody still copies from it.
        let old = if jobs.len() == KEPT { jobs.pop_front().and_then(Arc::into_inner) } else { None };
        let mut rooms = old.map(|job| job.rooms).unwrap_or_default();
        rooms.resize_with(n, Mutex::default);
        let job = Arc::new(Job { of: of.clone(), each, rooms, next: 0.into(), done: 0.into(), all: Condvar::new() });
        jobs.push_back(job.clone());
        for _ in 0..self.helpers {
            self.call.send(job.clone()).expect("a shelf's helpers wait as long as it is there");
        }
        job
    }

    /// The rows, in their order. Whoever comes for the same rows shares the work.
    pub fn take(&self, of: &Wanted, each: usize, gather: &Gather, into: &mut [u8]) {
        self.job(of, each).give(gather, into);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EACH: usize = 24;

    /// Rows that say which table, which word and which three before it they are for, eight bytes three times.
    fn said(of: &Wanted, at: usize) -> [u8; EACH] {
        let [a, b, c] = std::array::from_fn(|k| if at + k >= 3 { of.words[at + k - 3].0 } else { 2 });
        let first = u64::from(of.table == Table::BeforeFourteen) << 32 | u64::from(of.words[at].0);
        let mut row = [0; EACH];
        row[..8].copy_from_slice(&first.to_le_bytes());
        row[8..16].copy_from_slice(&(u64::from(a) << 32 | u64::from(b)).to_le_bytes());
        row[16..].copy_from_slice(&(u64::from(c) << 32 | at as u64).to_le_bytes());
        row
    }

    fn wanted(words: &Arc<[Word]>, table: Table, from: usize, rows: usize) -> Wanted {
        Wanted { table, words: words.clone(), from, rows }
    }

    #[test]
    fn four_cards_get_the_same_rows_and_they_are_gathered_once() {
        let (shelf, bell) = Shelf::new(3);
        let (words, other): (Arc<[Word]>, Arc<[Word]>) = ((0..20_000).map(|i| Word(i * 7 % 1009)).collect(), (0..20_000).map(|i| Word(i * 11 % 1013)).collect());
        let calls = AtomicUsize::new(0);
        let gather = |of: &Wanted, words: std::ops::Range<usize>, into: &mut [u8]| {
            calls.fetch_add(words.len(), Ordering::Relaxed);
            let mut past = of.past(words.start);
            for (at, row) in words.zip(into.chunks_exact_mut(EACH)) {
                let first = u64::from(of.table == Table::BeforeFourteen) << 32 | u64::from(of.words[at].0);
                row[..8].copy_from_slice(&first.to_le_bytes());
                row[8..16].copy_from_slice(&(u64::from(past[0].0) << 32 | u64::from(past[1].0)).to_le_bytes());
                row[16..].copy_from_slice(&(u64::from(past[2].0) << 32 | at as u64).to_le_bytes());
                past = [past[1], past[2], of.words[at]];
            }
        };
        // asked for ahead or not, the beginning of a text, its middle, a pass that is no multiple of a piece, another text, the other table
        let passes = [
            wanted(&words, Table::BeforeOne, 0, 4092), wanted(&words, Table::BeforeFourteen, 0, 4092), wanted(&other, Table::BeforeOne, 0, 4092),
            wanted(&words, Table::BeforeOne, 4092, 4092), wanted(&words, Table::BeforeOne, 8184, 257), wanted(&words, Table::BeforeOne, 1, 300),
        ];
        std::thread::scope(|scope| {
            for _ in 0..3 {
                let (bell, gather) = (bell.clone(), &gather);
                scope.spawn(move || while let Some(job) = bell.wait() { job.help(gather) });
            }
            for (n, of) in passes.iter().enumerate() {
                let before = calls.load(Ordering::Relaxed);
                if n % 2 == 0 {
                    let job = shelf.job(of, EACH);
                    assert!(Arc::ptr_eq(&job, &shelf.job(of, EACH)), "asked for twice, begun once");
                }
                std::thread::scope(|cards| {
                    for _ in 0..4 {
                        cards.spawn(|| {
                            let mut into = vec![0xaa; of.rows * EACH];
                            shelf.take(of, EACH, &gather, &mut into);
                            for (row, at) in into.chunks_exact(EACH).zip(of.from..) {
                                assert_eq!(row, said(of, at), "pass {n}, word {at}");
                            }
                        });
                    }
                });
                assert_eq!(calls.load(Ordering::Relaxed) - before, of.rows, "pass {n}: every word once");
            }
            // The helpers go home when the shelf does.
            drop(shelf);
        });
    }

    #[test]
    fn an_abandoned_half_written_pass_cannot_supply_its_successor() {
        let (shelf, _bell) = Shelf::new(0);
        let prompt = |ids: [Word; 3]| -> Arc<[Word]> { ids.repeat(4092).into() };
        let old = prompt([Word(2581), Word(270), Word(9637)]);
        let new = prompt([Word(9637), Word(270), Word(2581)]);
        let abandoned = wanted(&old, Table::BeforeOne, 4092, 4092);
        let job = shelf.job(&abandoned, EACH);
        let (paused, ready) = channel();
        let gather = |of: &Wanted, words: std::ops::Range<usize>, into: &mut [u8]| {
            for (at, row) in words.zip(into.chunks_exact_mut(EACH)) { row.copy_from_slice(&said(of, at)); }
        };
        std::thread::scope(|scope| {
            let (go, resume) = channel::<()>();
            let resume = Mutex::new(resume);
            let worker = job.clone();
            scope.spawn(move || worker.help(&|of, words, into| {
                if words.start == 4092 {
                    into.fill(0xaa);
                    paused.send(()).unwrap();
                    // A failed assertion in the caller also releases the helper.
                    if resume.lock().unwrap().recv().is_err() { return; }
                }
                gather(of, words, into);
            }));
            ready.recv().unwrap();
            for of in [
                wanted(&new, Table::BeforeOne, 4092, 4092),
                wanted(&old, Table::BeforeFourteen, 4092, 4092),
                wanted(&old, Table::BeforeOne, 0, 4092),
                wanted(&old, Table::BeforeOne, 4092, 4028),
            ] {
                assert!(!Arc::ptr_eq(&job, &shelf.job(&of, EACH)), "{of:?}");
                let mut into = vec![0; of.rows * EACH];
                shelf.take(&of, EACH, &gather, &mut into);
                assert!(into.chunks_exact(EACH).zip(of.from..).all(|(row, at)| row == said(&of, at)));
            }
            go.send(()).unwrap();
        });
    }

    #[test]
    fn what_has_made_room_is_gathered_again() {
        let (shelf, _bell) = Shelf::new(0);
        let words: Arc<[Word]> = (0..100_000).map(Word).collect();
        let gather = |of: &Wanted, words: std::ops::Range<usize>, into: &mut [u8]| {
            for (at, row) in words.zip(into.chunks_exact_mut(EACH)) { row.copy_from_slice(&said(of, at)); }
        };
        let pass = |n: usize| wanted(&words, Table::BeforeOne, n * 4092, if n % 3 == 2 { 700 } else { 4092 });
        // One card is as many passes behind the others as there is room for, and then one more. A job that somebody still holds keeps its rows.
        let held = shelf.job(&pass(0), EACH);
        held.help(&gather);
        for n in 0..3 * KEPT {
            for behind in [0, KEPT - 1, KEPT] {
                let Some(n) = n.checked_sub(behind) else { continue };
                let of = pass(n);
                let mut into = vec![0; of.rows * EACH];
                shelf.take(&of, EACH, &gather, &mut into);
                assert!(into.chunks_exact(EACH).zip(of.from..).all(|(row, at)| row == said(&of, at)), "pass {n}");
            }
        }
        let mut into = vec![0; 4092 * EACH];
        held.give(&gather, &mut into);
        assert!(into.chunks_exact(EACH).zip(0..).all(|(row, at)| row == said(&pass(0), at)));
        assert_eq!(shelf.jobs.lock().unwrap().len(), KEPT);
    }
}
