// SPDX-License-Identifier: Apache-2.0
use super::*;
use std::sync::{Barrier, mpsc::RecvTimeoutError};
use std::thread;
use talk::{End, Health, News};

const SECOND: Duration = Duration::from_secs(1);
const SHORT: Duration = Duration::from_millis(40);
const A: CardNo = CardNo(0);
const B: CardNo = CardNo(1);

fn trial() -> Watch {
    Watch::new(House::new(), 0, 2.try_into().unwrap(), 2.try_into().unwrap(), SECOND, SECOND)
}

#[test]
fn standing_card_breaks_every_wait_and_open_answer() {
    let w = trial();
    let (send, answer) = w.answer(|| {}).unwrap();
    send.send(News::Read { known: talk::Rows(0) }).unwrap();
    let r = w.order(PieceNo(41), "read", SECOND).unwrap();
    r.done(A, r.number()).unwrap();
    let stalled = r.clone();
    let card = thread::spawn(move || {
        stalled.step(B, "head", SHORT).unwrap();
        stalled.ticks(B, 13, 12).unwrap();
        while !stalled.watch.stop().load(Ordering::Acquire) {
            thread::yield_now();
        }
    });
    let other = w.order(PieceNo(42), "write", SECOND).unwrap();
    let report = w.wait_for_fault();
    card.join().unwrap();
    let reason = report.reason();
    for part in ["card 1", "41", "head", "13", "12"] {
        assert!(reason.contains(part), "{reason}");
    }
    assert!(matches!(answer.news.recv().unwrap(), News::Read { .. }));
    assert_eq!(answer.news.recv_timeout(SECOND), Err(RecvTimeoutError::Disconnected));
    assert!(send.send(News::End(End::Length)).is_err());
    assert!(other.done(B, other.number()).is_err());
    assert_eq!(w.health(), Health::Fault(reason));
}

#[test]
fn late_reply_cannot_beat_a_sleeping_watch() {
    let w = trial();
    let r = w.order(PieceNo(5), "decode", SHORT).unwrap();
    let card = thread::spawn(move || {
        thread::sleep(SHORT * 2);
        r.done(A, r.number())
    });
    assert!(card.join().unwrap().is_err());
    assert!(matches!(w.health(), Health::Fault(_)));
}

#[test]
fn only_a_complete_round_counts_and_the_door_cannot_keep_it_alive() {
    let w = Watch::new(House::new(), 0, 2.try_into().unwrap(), 2.try_into().unwrap(), SECOND, SHORT * 4);
    w.progress("load", 3, 4).unwrap();
    assert_eq!(w.health(), Health::Starting);
    let Idle::Probe(r) = w.idle(SECOND).unwrap() else { panic!() };
    assert!(matches!(w.idle(SECOND).unwrap(), Idle::Busy));
    r.done(B, r.number()).unwrap();
    assert_eq!(w.health(), Health::Starting);
    r.done(A, r.number()).unwrap();
    assert_eq!(w.health(), Health::Well);
    assert!(matches!(w.idle(SECOND).unwrap(), Idle::Sleep(_)));
    let door = w.clone();
    let reader = thread::spawn(move || {
        let mut seen = 0;
        while door.health() == Health::Well {
            seen += 1;
            thread::yield_now();
        }
        assert!(seen > 0);
        assert!(matches!(door.health(), Health::Fault(_)));
    });
    thread::sleep(SHORT * 3);
    assert!(matches!(w.idle(SHORT).unwrap(), Idle::Probe(_)));
    w.wait_for_fault();
    reader.join().unwrap();
}

#[test]
fn a_previous_rounds_flag_is_a_fault() {
    let w = trial();
    let first = w.order(PieceNo(1), "read", SECOND).unwrap();
    let next = w.order(PieceNo(2), "read", SECOND).unwrap();
    assert!(next.done(A, first.number()).is_err());
    assert!(matches!(w.health(), Health::Fault(_)));
}

#[test]
fn simultaneous_faults_leave_one_reason() {
    let w = trial();
    let together = Arc::new(Barrier::new(2));
    let faults = ["one", "two"].map(|name| {
        let (w, together) = (w.clone(), together.clone());
        thread::spawn(move || {
            together.wait();
            w.trip(Cause::Card(Fault::refused(name)));
            w.health()
        })
    });
    for fault in faults {
        assert_eq!(fault.join().unwrap(), w.health());
    }
    assert!(matches!(w.health(), Health::Fault(s) if s == "one" || s == "two"));
}

#[test]
fn slots_return_only_after_all_cards_and_never_replace_a_live_wait() {
    let w = trial();
    let r = w.order(PieceNo(1), "read", SECOND).unwrap();
    let _pending = w.order(PieceNo(2), "read", SECOND).unwrap();
    r.done(A, r.number()).unwrap();
    r.done(B, r.number()).unwrap();
    let next = w.order(PieceNo(3), "write", SECOND).unwrap();
    next.done(A, next.number()).unwrap();
    assert!(w.order(PieceNo(4), "write", SECOND).is_err());
    assert!(matches!(w.health(), Health::Fault(s) if s.contains("capacity")));
}

#[test]
fn no_desk_means_stale_health_even_with_no_requests() {
    let w = Watch::new(House::new(), 0, 2.try_into().unwrap(), 1.try_into().unwrap(), SECOND, SHORT);
    let r = w.order(PieceNo(1), "write", SECOND).unwrap();
    r.done(A, r.number()).unwrap();
    r.done(B, r.number()).unwrap();
    let (sender, answer) = w.answer(|| {}).unwrap();
    sender.send(News::End(End::Length)).unwrap();
    assert_eq!(answer.news.recv().unwrap(), News::End(End::Length));
    assert!(sender.send(News::End(End::Length)).is_err());
    assert!(w.wait_for_fault().reason().contains("no complete round"));
}

#[test]
fn rows_from_a_slow_drive_make_nobody_late_and_a_hang_after_them_is_found() {
    const LIMIT: Duration = Duration::from_millis(200);
    let row = LastRow::default();
    let w = Watch::new(House::new(), 0, 2.try_into().unwrap(), 3.try_into().unwrap(), SECOND * 60, LIMIT * 2);
    w.fed_by(&row);
    let first = w.order(PieceNo(1), "an order", LIMIT).unwrap();
    [A, B].into_iter().for_each(|card| first.done(card, first.number()).unwrap());
    // One card has begun its piece, the next piece waits for both.
    let orders = [2, 3].map(|n| w.order(PieceNo(n), "an order", LIMIT).unwrap());
    orders[0].step(A, "read and copy", SECOND).unwrap();
    let rows = || {
        let start = Instant::now();
        while start.elapsed() < LIMIT * 6 {
            thread::sleep(LIMIT / 10);
            row.came();
            w.phase().unwrap();
        }
    };
    rows();
    // A step that begins now has its order's whole time again, not what was left of it.
    orders[0].step(B, "read and copy", SECOND).unwrap();
    rows();
    orders.iter().for_each(|order| order.done(A, order.number()).unwrap());
    orders[0].done(B, orders[0].number()).unwrap();
    // No row comes any more, and card 1 never does the other piece.
    let last = row.at();
    let reason = w.wait_for_fault().reason();
    let after = last.elapsed();
    assert!(after >= LIMIT && after < LIMIT * 2, "found {after:?} after the last row");
    assert!(reason.contains("card 1") && reason.contains("order 3"), "{reason}");
}
