// SPDX-License-Identifier: Apache-2.0
//! Six edge-case tests for paired eight-card loans on top of the learning expert store:
//! 1. A loan asked for while an expert is on its way into one of its places.
//! 2. An exchange proposed during the loan.
//! 3. A writer's round between two groups (and attempting a writer round while a loan is open).
//! 4. A chat cancelled during the loan.
//! 5. Two long prompts one behind the other.
//! 6. The end of the loan while the return queue is late (`runner::mail::walk` sequence).
use super::bank_model::{RefillState, SimCard, routes};
use super::*;
use crate::strangers::answer;
use crate::sweep_tests::family_for;
use desk::{Ask, Command, Desk, Draw, Order, Pos, Question, Rows, Time, Word};
use model::{Family, Part, Wishes};
use std::collections::VecDeque;

struct EightBoard {
    desk: Desk<crate::Policy>,
    parts: Vec<crate::Share>,
    keepers: Vec<Arc<Keeper>>,
    sim: Vec<SimCard>,
    now: Time,
    turn: u32,
}

impl EightBoard {
    fn new(chats: u8) -> Self {
        let wishes = Wishes {
            chats: Some(chats),
            longest: Some(Pos(524_288)),
            pass: Some(Rows(32_736)),
            ..Wishes::default()
        };
        let mut fit = family_for(8).using_paired(true).fit(33_775_157_248, &wishes).unwrap();
        let keepers = fit.parts.last().unwrap().keepers.clone();
        let exchange: Mail = Vec::from_iter((0..keepers.len() * 22_020_096).map(|_| AtomicU32::new(0))).leak();
        keepers
            .iter()
            .zip(exchange.chunks(22_020_096))
            .for_each(|(keeper, words)| keeper.bind(words).unwrap());
        let desk = Desk::new(fit.batching.clone(), fit.settings);
        let parts = std::mem::take(&mut fit.parts);
        let sim = parts.iter().enumerate().map(|(r, p)| SimCard::new(p, &keepers[r / 4])).collect();
        Self { desk, parts, keepers, sim, now: Time(0), turn: 0 }
    }

    fn text(n: u32, salt: u32) -> Arc<[Word]> {
        (0..n).map(|i| Word(1000 + (i.wrapping_mul(7919).wrapping_add(salt * 31)) % 100_000)).collect()
    }

    fn ask(n: u32, salt: u32, most: u32) -> Ask {
        Ask {
            question: Question {
                prompt: Self::text(n, salt),
                most: Rows(most),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        }
    }

    fn publish_card0(&self, board: usize, order: &Order) {
        let keeper = &self.keepers[board];
        let words = keeper.words().unwrap();
        let first_card = &self.sim[4 * board];
        match order {
            Order::Write { rounds, .. } => {
                let rows = rounds[0].words.len();
                let log = &words[room::log(&keeper.layers, order.piece())];
                for (n, word) in log.iter().enumerate() {
                    let layer = n / 36;
                    let route = n % 36;
                    let expert = if route < 6 * rows {
                        u32::from(routes(order.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                    } else {
                        EXPERTS as u32
                    };
                    word.store(expert | ((order.piece().0 as u32) << 9), Relaxed);
                }
            }
            _ if prompt(order, board).is_some() => {
                let [dir, hist] = room::left(&keeper.layers, order.piece()).map(|area| &words[area]);
                dir.iter().zip(&first_card.directory).for_each(|(w, &p)| w.store(p as u32, Relaxed));
                hist.iter().zip(&first_card.history).for_each(|(w, &h)| w.store(h, Relaxed));
            }
            _ => (),
        }
    }

    fn step_order(&mut self, order: &Order, deliver_copies: bool) -> Result<(), String> {
        for (r, part) in self.parts.iter_mut().enumerate() {
            if !order.passes_by(r, 8) {
                self.sim[r].letter(part, order);
            }
        }
        for board in 0..2 {
            let keeper = &self.keepers[board];
            for rank in 0..CARDS {
                let r = 4 * board + rank;
                if order.passes_by(r, 8) {
                    continue;
                }
                self.sim[r].run(&self.parts[r], keeper, order)?;
            }
            self.publish_card0(board, order);
            for rank in 0..CARDS {
                let r = 4 * board + rank;
                if order.passes_by(r, 8) {
                    continue;
                }
                self.parts[r].ended(order)?;
            }
            self.parts[4 * board].thinks()?;
            if deliver_copies {
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    loop {
                        self.sim[r].carries(&mut self.parts[r], keeper, false)?;
                        if self.sim[r].copies.is_empty() {
                            break;
                        }
                        self.sim[r].arrive()?;
                    }
                }
            }
        }
        self.now = Time(self.now.0 + if matches!(order, Order::Write { .. }) { 30_000 } else { 90_000 });
        self.desk.done(order.piece(), answer(order, &mut self.turn));
        Ok(())
    }

    fn assert_boards_consistent(&self) {
        for board in 0..2 {
            let ref_dir = &self.sim[4 * board].directory;
            for rank in 1..CARDS {
                assert_eq!(&self.sim[4 * board + rank].directory, ref_dir, "board {board} card {rank} directory diverged");
            }
            let b = self.keepers[board].lock().unwrap();
            assert_eq!(b.account, Account::Host, "board {board} did not return to Host");
            assert_eq!(self.sim[4 * board].directory, b.stock.directory(), "board {board} host/card directory diverged");
            assert_eq!(self.sim[4 * board].refill_state, RefillState::Free, "board {board} refill state not Free");
            assert!(self.sim[4 * board].refill_queue.is_empty(), "board {board} refill queue not empty");
        }
    }
}

/// 1. A loan is asked for while an expert is on its way into a lent place (bank.pool / prompt scratch)
///    and into own places on board P. In-flight carrier copies must drain before `experts_refill` runs,
///    and no `Coming` place may be lent or overwritten.
#[test]
fn loan_asked_for_while_expert_is_on_its_way_into_a_lent_place() {
    let mut b = EightBoard::new(2);
    // Warm up board P's learning store with a short writer so carrier populates lent places and starts moves.
    b.desk.arrive(EightBoard::ask(64, 1, 20), b.now).unwrap();
    while !b.desk.is_idle() {
        let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
        b.step_order(&order, true).unwrap();
    }
    // Now start a second writer, let it do several rounds, and leave carrier copies IN FLIGHT (not arrived!)
    // on board P right before a 70K paired read opens.
    b.desk.arrive(EightBoard::ask(64, 2, 8), b.now).unwrap();
    while !b.desk.is_idle() {
        let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
        b.step_order(&order, false).unwrap();
        // Pull carrier copies into flight on board P without arriving all of them.
        for r in 4..8 {
            b.sim[r].carries(&mut b.parts[r], &b.keepers[1], false).unwrap();
        }
    }
    // Ensure board P genuinely has in-flight carrier copies before the loan opens.
    for r in 4..8 {
        b.sim[r].carries(&mut b.parts[r], &b.keepers[1], false).unwrap();
    }
    assert!(
        b.sim[4..8].iter().any(|s| !s.copies.is_empty()),
        "expected in-flight carrier copies on board P before paired read opens"
    );

    // Arrive a 70K prompt alone -> triggers a paired loan while carrier copies are in flight on P!
    b.desk.arrive(EightBoard::ask(70_000, 3, 4), b.now).unwrap();
    while !b.desk.is_idle() {
        let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
        b.step_order(&order, true)
            .unwrap_or_else(|why| panic!("paired read with in-flight carrier copies failed at {:?}: {why}", order.piece()));
    }
    assert_eq!(b.sim[4].loans_opened, 1, "expected one paired loan to open");
    assert_eq!(b.sim[4].loans_closed, 1, "expected one paired loan to close");
    b.assert_boards_consistent();
}

/// 2. An exchange proposed during the loan must never touch any lent place (not free, not target, not source).
#[test]
fn exchange_proposed_during_the_loan() {
    let mut b = EightBoard::new(2);
    b.desk.arrive(EightBoard::ask(70_000, 11, 2), b.now).unwrap();
    let Some(Command::Pass(open_order)) = b.desk.next_pipeline(b.now) else { panic!("expected opening order") };
    b.step_order(&open_order, false).unwrap();
    assert_eq!(b.sim[4].loans_opened, 1, "expected loan to open on first order");

    // During the loan, board P must offer no carrier moves and Stock::decide must never touch loaned places.
    {
        let mut board = b.keepers[1].lock().unwrap();
        assert_ne!(board.account, Account::Host, "board P must not stay in Account::Host during a loan");
        // Drive huge demand into layers 29..40 and propose an exchange during the loan.
        let fake_picks: Vec<[u16; PICKS]> = (0..20).map(|_| [0, 1, 2, 3, 4, 5]).collect();
        board.rule.seen(0, &fake_picks, 1);
        let before_dir = board.stock.directory().to_vec();
        board.decide();
        assert_eq!(
            board.stock.directory(),
            before_dir.as_slice(),
            "Stock::decide modified directory / evicted a resident during an active loan"
        );
    }
    for r in 4..8 {
        let carry = b.parts[r].carry(b.sim[r].through, false).unwrap();
        assert_eq!(carry, model::Carry::Nothing, "board P rank {r} offered a carrier copy during an active loan");
    }

    // Drain the rest of the paired read cleanly.
    while !b.desk.is_idle() {
        let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
        b.step_order(&order, true).unwrap();
    }
    assert_eq!(b.sim[4].loans_closed, 1);
    b.assert_boards_consistent();
}

/// 3. A writer's round between two groups:
/// - (a) While a writer is active beside a 70K prompt, no loan opens and writer rounds interleave cleanly.
/// - (b) Attempting an `Order::Write` on board P while a loan is open must be refused immediately.
/// - (c) Writing rounds between two paired reads move layer 29..40 places across `Pool::own`, and the
///   second paired read must borrow the live moved places without corrupting layers 20..28.
#[test]
fn writers_round_between_two_groups() {
    // (a) Writer beside a 70K prompt: no loan, writer rounds between groups.
    {
        let mut b = EightBoard::new(2);
        b.desk.arrive(EightBoard::ask(64, 21, 500), b.now).unwrap();
        while !matches!(b.desk.next_pipeline(b.now), Some(Command::Pass(o)) if {
            let is_w = matches!(o, Order::Write { .. });
            b.step_order(&o, true).unwrap();
            is_w
        }) {}
        let reader = b.desk.arrive(EightBoard::ask(70_000, 22, 2), b.now).unwrap();
        let (mut writes_beside, mut reader_done) = (0usize, false);
        while !reader_done {
            let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
            if matches!(order, Order::Write { .. }) {
                writes_beside += 1;
            }
            for (r, part) in b.parts.iter_mut().enumerate() {
                if !order.passes_by(r, 8) {
                    b.sim[r].letter(part, &order);
                }
            }
            for board in 0..2 {
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    if !order.passes_by(r, 8) {
                        b.sim[r].run(&b.parts[r], &b.keepers[board], &order).unwrap();
                    }
                }
                b.publish_card0(board, &order);
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    if !order.passes_by(r, 8) {
                        b.parts[r].ended(&order).unwrap();
                    }
                }
                b.parts[4 * board].thinks().unwrap();
            }
            b.now = Time(b.now.0 + 30_000);
            for got in b.desk.done(order.piece(), answer(&order, &mut b.turn)) {
                if got.chat == reader && got.finish.is_some() {
                    reader_done = true;
                }
            }
        }
        assert!(writes_beside > 10, "expected writer rounds beside multi-group read, got {writes_beside}");
        assert_eq!(b.sim[4].loans_opened, 0, "paired loan must not open while a writer is active");
    }

    // (b) Writer rounds between two paired reads move layer 29..40 places across Pool::own;
    //     second paired read must use the live places and leave layers 20..28 intact.
    {
        let mut b = EightBoard::new(2);
        let initial_p_dir = b.sim[4].directory.clone();
        b.desk.arrive(EightBoard::ask(70_000, 23, 25), b.now).unwrap();
        while !b.desk.is_idle() {
            let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
            b.step_order(&order, true).unwrap();
        }
        assert_eq!((b.sim[4].loans_opened, b.sim[4].loans_closed), (1, 1));
        assert_ne!(b.sim[4].directory, initial_p_dir, "expected writer rounds to move experts on board P");

        // Second paired read after Stock moved experts across layers 20..40.
        b.desk.arrive(EightBoard::ask(70_000, 24, 4), b.now).unwrap();
        let Some(Command::Pass(open_order)) = b.desk.next_pipeline(b.now) else { panic!("expected second loan open") };
        b.step_order(&open_order, false).unwrap();

        // Directly feeding an Order::Write to board P's Keeper while a loan is open must fail at once.
        let bogus_write = Order::Write {
            piece: units::PieceNo(999_999),
            rounds: vec![desk::Round {
                words: vec![Word(42)],
                parents: vec![],
                no: units::RoundNo(1),
                chat: units::ChatNo(99),
                slot: units::SlotNo(0),
                from: Pos(10),
                rows: Rows(1),
                draw: Draw::Greedy,
                scores: vec![],
                pages: Default::default(),
                beside_prompt: false,
                copies_on: false,
            }],
        };
        assert!(
            b.keepers[1].begin(0, &bogus_write).is_err(),
            "board P Keeper must refuse an Order::Write while places are lent"
        );

        while !b.desk.is_idle() {
            let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
            b.step_order(&order, true).unwrap();
        }
        assert_eq!((b.sim[4].loans_opened, b.sim[4].loans_closed), (2, 2));
        b.assert_boards_consistent();
    }
}

/// 4. A chat cancelled during the loan (during Split::Start and during Split::Last) drains all restores,
///    returns board P to Account::Host, and allows a subsequent writer and paired read.
#[test]
fn chat_cancelled_during_the_loan() {
    for cancel_at in [1usize, 120, 220] {
        let mut b = EightBoard::new(2);
        let chat = b.desk.arrive(EightBoard::ask(128_000, 31 + cancel_at as u32, 4), b.now).unwrap();
        let mut issued = 0usize;
        while !b.desk.is_idle() {
            let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
            issued += 1;
            if issued == cancel_at {
                assert!(b.desk.leave(chat));
            }
            b.step_order(&order, true)
                .unwrap_or_else(|why| panic!("cancel_at={cancel_at} failed at {:?}: {why}", order.piece()));
        }
        assert_eq!((b.sim[4].loans_opened, b.sim[4].loans_closed), (1, 1), "cancel_at={cancel_at}");
        b.assert_boards_consistent();

        // Follow with a writer round to prove every restored expert of layers 29..40 is readable.
        b.desk.arrive(EightBoard::ask(32, 40 + cancel_at as u32, 4), b.now).unwrap();
        while !b.desk.is_idle() {
            let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
            b.step_order(&order, true)
                .unwrap_or_else(|why| panic!("post-cancel writer (cancel_at={cancel_at}) failed: {why}"));
        }
        b.assert_boards_consistent();
    }
}

/// 5. Two long prompts one behind the other (with AHEAD=3 pipelining, and also a cancelled short
///    `Order::Read` still in flight on board P when a long prompt's loan opens).
#[test]
fn two_long_prompts_one_behind_the_other() {
    let mut b = EightBoard::new(3);
    // Part A: short chat arrives, gets an Order::Read in flight, then leaves before it finishes on P;
    // meanwhile a 70K prompt arrives and immediately opens a paired loan while Account::Cards is still open!
    let short = b.desk.arrive(EightBoard::ask(200, 51, 4), b.now).unwrap();
    let Some(Command::Pass(short_order)) = b.desk.next_pipeline(b.now) else { panic!("expected short Order::Read") };
    assert!(matches!(short_order, Order::Read { .. }));
    assert!(b.desk.leave(short));
    b.desk.arrive(EightBoard::ask(70_000, 52, 1), b.now).unwrap();
    let Some(Command::Pass(open_order)) = b.desk.next_pipeline(b.now) else { panic!("expected paired open behind short") };

    // Both letters are written while short_order is still on the GPU!
    for (r, part) in b.parts.iter_mut().enumerate() {
        b.sim[r].letter(part, &short_order);
        b.sim[r].letter(part, &open_order);
    }
    let mut in_flight = VecDeque::from([short_order, open_order]);
    // Queue a second 70K prompt right behind the first one.
    b.desk.arrive(EightBoard::ask(70_000, 53, 1), b.now).unwrap();
    while !b.desk.is_idle() || !in_flight.is_empty() {
        while in_flight.len() < 3 {
            let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { break };
            for (r, part) in b.parts.iter_mut().enumerate() {
                if !order.passes_by(r, 8) {
                    b.sim[r].letter(part, &order);
                }
            }
            in_flight.push_back(order);
        }
        let order = in_flight.pop_front().expect("pipeline stalled");
        for board in 0..2 {
            for rank in 0..CARDS {
                let r = 4 * board + rank;
                if !order.passes_by(r, 8) {
                    b.sim[r].run(&b.parts[r], &b.keepers[board], &order)
                        .unwrap_or_else(|why| panic!("two long prompts failed at {:?}: {why}", order.piece()));
                }
            }
            b.publish_card0(board, &order);
            for rank in 0..CARDS {
                let r = 4 * board + rank;
                if !order.passes_by(r, 8) {
                    b.parts[r].ended(&order).unwrap();
                }
            }
            b.parts[4 * board].thinks().unwrap();
            for rank in 0..CARDS {
                let r = 4 * board + rank;
                b.sim[r].carries(&mut b.parts[r], &b.keepers[board], false).unwrap();
                let _ = b.sim[r].arrive();
            }
        }
        b.now = Time(b.now.0 + 90_000);
        b.desk.done(order.piece(), answer(&order, &mut b.turn));
    }
    for card in &mut b.sim {
        while !card.copies.is_empty() {
            card.arrive().unwrap();
        }
    }
    // Part B: once idle, a third 70K prompt arrives alone and opens a second paired loan back to back.
    assert_eq!((b.sim[4].loans_opened, b.sim[4].loans_closed), (1, 1), "second overlapping prompt must stay unpaired");
    b.desk.arrive(EightBoard::ask(70_000, 54, 1), b.now).unwrap();
    while !b.desk.is_idle() {
        let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled on third prompt") };
        b.step_order(&order, true)
            .unwrap_or_else(|why| panic!("second sequential paired prompt failed at {:?}: {why}", order.piece()));
    }
    assert_eq!((b.sim[4].loans_opened, b.sim[4].loans_closed), (2, 2));
    b.assert_boards_consistent();
}

/// 6. The end of the loan while the return queue is late:
///    card 4 finishes Loan::Close and switches board P back to Account::Host while card 5's
///    return queue (`refills.queue` + `back` queue) is still late, and a later order is in line.
///    `runner::walk_line` must keep endings in line sequence and `Stock::take` must hold back
///    any carrier copy into returned places until all four cards have ended Loan::Close.
#[test]
fn end_of_loan_while_return_queue_is_late() {
    let mut b = EightBoard::new(2);
    // Run a 70K paired read and cancel at part 1 so Loan::Close is the final order of the prompt,
    // immediately followed by a short writer whose rounds trigger carrier moves on board P.
    let chat = b.desk.arrive(EightBoard::ask(70_000, 61, 1), b.now).unwrap();
    let Some(Command::Pass(first)) = b.desk.next_pipeline(b.now) else { panic!("expected first") };
    assert!(b.desk.leave(chat));
    b.step_order(&first, true).unwrap();

    // Advance until right before Loan::Close (last part of Split::Last on board P).
    let close_order = loop {
        let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("expected Loan::Close") };
        let is_close = matches!(&order, Order::Part { work, .. } if work[1].as_ref().is_some_and(|w| w.of > 20 && w.end == w.of));
        if is_close {
            break order;
        }
        b.step_order(&order, true).unwrap();
    };
    assert_eq!(b.sim[4].refill_state, RefillState::Finishing, "expected Finishing state before Loan::Close");
    assert_eq!(b.sim[5].refill_state, RefillState::Finishing, "expected Finishing state on card 5");

    // Issue letters for Loan::Close on all 8 cards.
    for (r, part) in b.parts.iter_mut().enumerate() {
        b.sim[r].letter(part, &close_order);
    }
    // Board X finishes Loan::Close normally.
    for r in 0..4 {
        b.sim[r].run(&b.parts[r], &b.keepers[0], &close_order).unwrap();
        if r == 0 {
            b.publish_card0(0, &close_order);
        }
        b.parts[r].ended(&close_order).unwrap();
    }
    // On board P: cards 4, 6, 7 finish Loan::Close (including refill join), while card 5's
    // refill queue is STILL LATE (has NOT finished Loan::Close yet!).
    for r in [4usize, 6, 7] {
        b.sim[r].run(&b.parts[r], &b.keepers[1], &close_order).unwrap();
        if r == 4 {
            b.publish_card0(1, &close_order);
        }
        b.parts[r].ended(&close_order).unwrap();
    }
    // Card 4 already reported `left()`, so board P is back in Account::Host and can plan moves!
    assert_eq!(b.keepers[1].lock().unwrap().account, Account::Host, "card 4 should have returned account to Host");

    // Drive demand so Stock::decide on board P schedules evictions from layers 29..40!
    {
        let mut board = b.keepers[1].lock().unwrap();
        let picks: Vec<[u16; PICKS]> = (0..20)
            .map(|l| {
                let away: Vec<u16> = (0..EXPERTS as u16)
                    .filter(|&e| board.stock.directory()[l * EXPERTS + usize::from(e)] == -1)
                    .take(PICKS)
                    .collect();
                [away[0], away[1], away[2], away[3], away[4], away[5]]
            })
            .collect();
        for _ in 0..40 {
            board.rule.seen(0, &picks, 1);
        }
        board.decide();
        assert!(board.stock.offered()[0] > 0, "expected Stock to plan moves after Loan::Close");
    }

    // While card 5's refill_queue is STILL LATE (before card 5 runs/ends Loan::Close),
    // carrier on card 5 MUST NOT touch any returned place (would race with card 5's refill_queue)!
    b.sim[5]
        .carries(&mut b.parts[5], &b.keepers[1], false)
        .expect("carrier on card 5 raced with late refill_queue before card 5 ended Loan::Close!");

    // Also verify `runner::walk_line` holds a later order's ending behind late Loan::Close on card 5.
    #[derive(Debug)]
    struct Entry {
        piece: u64,
        back: Option<u64>,
        main: Option<u64>,
        on_card: bool,
        left: bool,
    }
    let mut line = [
        Entry { piece: close_order.piece().0, back: Some(1), main: None, on_card: true, left: false },
        Entry { piece: close_order.piece().0 + 1, back: None, main: Some(1), on_card: true, left: false },
    ];
    let mut left_pieces = vec![];
    // Later order finished on `main` (tick 1), while Loan::Close is still pending on `back` (tick 0 < 1).
    runner::walk_line(
        &mut line,
        1,
        0,
        |e, m, bk| -> Result<(), ()> {
            if e.back.is_some_and(|t| t <= bk) || e.main.is_some_and(|t| t <= m) {
                e.on_card = false;
            }
            Ok(())
        },
        |e| e.on_card,
        |e| &mut e.left,
        |e| {
            left_pieces.push(e.piece);
            Ok(())
        },
    )
    .unwrap();
    assert!(left_pieces.is_empty(), "walk_line released later order before late Loan::Close: {left_pieces:?}");

    // Now card 5's refill_queue and back queue finish Loan::Close!
    b.sim[5].run(&b.parts[5], &b.keepers[1], &close_order).unwrap();
    runner::walk_line(
        &mut line,
        1,
        1,
        |e, m, bk| -> Result<(), ()> {
            if e.back.is_some_and(|t| t <= bk) || e.main.is_some_and(|t| t <= m) {
                e.on_card = false;
            }
            Ok(())
        },
        |e| e.on_card,
        |e| &mut e.left,
        |e| {
            left_pieces.push(e.piece);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(left_pieces, [close_order.piece().0, close_order.piece().0 + 1]);
    b.parts[5].ended(&close_order).unwrap();
    b.desk.done(close_order.piece(), answer(&close_order, &mut b.turn));

    // Now all four cards ended Loan::Close: carrier can safely deliver moves!
    for r in 4..8 {
        loop {
            b.sim[r].carries(&mut b.parts[r], &b.keepers[1], false).unwrap();
            if b.sim[r].copies.is_empty() {
                break;
            }
            b.sim[r].arrive().unwrap();
        }
    }
    // Issue a follow-up prompt + write round so the host publishes the carried directory to all cards
    // and HostSix verifies every restored and newly-carried expert in place.
    b.desk.arrive(EightBoard::ask(16, 62, 2), b.now).unwrap();
    while !b.desk.is_idle() {
        let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("desk stalled") };
        b.step_order(&order, true).unwrap();
    }
    assert_eq!(b.sim[5].loans_closed, 1);
    b.assert_boards_consistent();
}

/// When a paired long read is cancelled while a group is in `stages[0]` (Board X), that group drains
/// alone on Board P (`work = [None, Some(Group)]`). After `part == 0` hands off, Board X clears
/// `parked`, reopens its lent places (`Board::lend`), and carries resident experts into `m.q`.
/// On subsequent parts `Works::of(order, 0)` returns `Works::Round`, leaving `m.q` open when
/// `Finish::return_layer(14)` (`appended(14)`) writes layer 14's returned KV keys into `m.q`,
/// overwriting a live resident expert in Board X's directory without shutting or draining it.
#[test]
fn fp_1_cancelled_paired_read_return_layer_14_overwrites_board_x_lent_expert_in_q() {
    let mut b = EightBoard::new(3);
    // 1. Warm up Board X with a short writer so Rule::worth triggers hurried carrier moves (BUSY = 16).
    b.desk.arrive(EightBoard::ask(64, 1, 24), b.now).unwrap();
    while !b.desk.is_idle() {
        let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { panic!("stalled") };
        b.step_order(&order, true).unwrap();
    }

    // 2. Start a 16-row short prompt (puts `short(64)`, which includes Board X's lent place in `m.q`,
    //    at the front of `Stock::shut`), cancel it while in flight, and open a 70K paired read behind it.
    let short = b.desk.arrive(EightBoard::ask(16, 2, 1), b.now).unwrap();
    let Some(Command::Pass(short_order)) = b.desk.next_pipeline(b.now) else { panic!("expected short") };
    assert!(b.desk.leave(short));
    let long = b.desk.arrive(EightBoard::ask(70_000, 3, 2), b.now).unwrap();
    let Some(Command::Pass(open_order)) = b.desk.next_pipeline(b.now) else { panic!("expected open") };
    for (r, part) in b.parts.iter_mut().enumerate() {
        if !short_order.passes_by(r, 8) {
            b.sim[r].letter(part, &short_order);
        }
        if !open_order.passes_by(r, 8) {
            b.sim[r].letter(part, &open_order);
        }
    }
    // 3. Cancel the 70K paired read while Group 1 is still on Board X.
    assert!(b.desk.leave(long));

    let mut in_flight = VecDeque::from([short_order, open_order]);
    while !b.desk.is_idle() || !in_flight.is_empty() {
        while in_flight.len() < 2 {
            let Some(Command::Pass(order)) = b.desk.next_pipeline(b.now) else { break };
            for (r, part) in b.parts.iter_mut().enumerate() {
                if !order.passes_by(r, 8) {
                    b.sim[r].letter(part, &order);
                }
            }
            in_flight.push_back(order);
        }
        let order = in_flight.pop_front().expect("stalled");
        let works_x = Works::of(&order, 0);
        let beside_x = b.parts[0].m.hand.as_ref().unwrap().beside(works_x).unwrap();
        let steps_x = b.parts[0].steps(&b.parts[0].shape(&order));
        let mut lent_hits = vec![];
        for step in &steps_x {
            for (what, spot) in crate::share::beside_experts(step) {
                if spot.on == doors::On::Here && spot.bytes > 0 && beside_x.iter().any(|l| spot.meets(*l)) {
                    let is_key = b.parts[0]
                        .m
                        .slots
                        .iter()
                        .flat_map(|s| s.cache.values())
                        .any(|k| k.at <= spot.at && spot.end() <= k.end());
                    if !is_key {
                        lent_hits.push((what, spot));
                    }
                }
            }
        }
        for board in 0..2 {
            for rank in 0..CARDS {
                let r = 4 * board + rank;
                if !order.passes_by(r, 8) {
                    b.sim[r].run(&b.parts[r], &b.keepers[board], &order).unwrap();
                }
            }
            b.publish_card0(board, &order);
            for rank in 0..CARDS {
                let r = 4 * board + rank;
                if !order.passes_by(r, 8) {
                    b.parts[r].ended(&order).unwrap();
                }
            }
            b.parts[4 * board].thinks().unwrap();
            for rank in 0..CARDS {
                let r = 4 * board + rank;
                loop {
                    b.sim[r].carries(&mut b.parts[r], &b.keepers[board], false).unwrap();
                    if b.sim[r].copies.is_empty() {
                        break;
                    }
                    b.sim[r].arrive().unwrap();
                }
            }
        }
        assert!(
            lent_hits.is_empty(),
            "Board X {:?}: wrote into open lent places {lent_hits:?} while Works::Round={}",
            order.piece(),
            matches!(works_x, Works::Round),
        );
        b.now = Time(b.now.0 + 90_000);
        b.desk.done(order.piece(), answer(&order, &mut b.turn));
    }
    b.assert_boards_consistent();
}
