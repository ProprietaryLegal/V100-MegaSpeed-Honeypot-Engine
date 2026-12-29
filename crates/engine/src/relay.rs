// SPDX-License-Identifier: Apache-2.0
//! The two desks never wait on each other. Only the home desk releases
//! the loan, after all its ranks have accepted the return.
use crate::{Event, Running};
use desk::{Prompt, Question, relay::{Event as Change, Match, Port, State}};
use std::sync::{Arc, Mutex, mpsc::{Sender, sync_channel}};
use units::{ChatNo, PieceNo, Pos, Rows, SlotNo};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Held {
    home: usize,
    chat: ChatNo,
    slot: SlotNo,
    through: Pos,
}

#[derive(Debug)]
struct Loan {
    held: Held,
    piece: PieceNo,
    prompt: Option<Prompt>,
}

#[derive(Debug)]
pub(super) struct Table {
    idle: [bool; 2],
    state: State,
    loan: Option<Loan>,
    following: Option<(State, Loan)>,
    last: Option<Held>,
    closed: bool,
}

pub(super) type Pair = Arc<Mutex<Table>>;

impl Table {
    fn change(&mut self, event: Change) {
        self.state = self.state.step(event).expect("legal loan transition");
    }

    pub(super) fn close(&mut self) {
        self.closed = true;
    }

    pub(super) fn arriving(&mut self, team: usize) {
        self.idle[team] = false;
    }
}

#[derive(Debug)]
struct Seat {
    team: usize,
    next: Sender<Event>,
    table: Pair,
}

pub(super) fn connect(teams: &[Running], ports: &[Option<Port>]) -> Option<Pair> {
    if ports.iter().all(Option::is_none) { return None }
    let [Some(first), Some(second)] = ports else {
        panic!("unmatched lending desk");
    };
    let table = Arc::new(Mutex::new(Table {
        idle: [true; 2], state: State::Free, loan: None, following: None, last: None, closed: false,
    }));
    for (team, port) in [first, second].into_iter().enumerate() {
        port.connect(Arc::new(Seat { team, next: teams[1 - team].inbox.clone(), table: table.clone() }));
    }
    eprintln!("honeypot: two desks lending idle cards for long reads");
    Some(table)
}

impl Match for Seat {
    fn turn(&self, idle: bool) -> Option<Prompt> {
        let mut t = self.table.lock().unwrap();
        t.idle[self.team] = idle;
        let loan = t.loan.as_mut().filter(|loan| loan.held.home != self.team)?;
        let prompt = if let Some(p) = loan.prompt.take() {
            t.change(Change::Take);
            p
        } else {
            let (state, loan) = t.following.as_mut()?;
            let p = loan.prompt.take()?;
            *state = state.step(Change::Take).expect("take following loan");
            p
        };
        if desk::relay::tracing() {
            eprintln!("relay take team {} from {} rows {}", self.team, prompt.from.0, prompt.rows.0);
        }
        Some(prompt)
    }

    fn offer(&self, piece: PieceNo, p: &Prompt) -> bool {
        let mut t = self.table.lock().unwrap();
        if t.closed || t.state != State::Free || !t.idle[1 - self.team] { return false }
        let held = Held { home: self.team, chat: p.chat, slot: p.slot, through: p.from };
        // A new reader may bring a complete opening. After that the
        // same reader must have returned every intervening row.
        if p.from != Pos::ZERO && p.start.is_none() && t.last != Some(held) { return false }
        if p.pages.common.read_only > p.from || p.pages.window.read_only > p.from { return false }
        let held = Held { through: p.from.plus(p.rows), ..held };
        self.wake(&mut t, piece, p);
        t.change(Change::Book);
        t.loan = Some(Loan { held, piece, prompt: Some(p.clone()) });
        true
    }

    fn follow(&self, previous: PieceNo, piece: PieceNo, issue: &mut dyn FnMut() -> Prompt) -> Option<Prompt> {
        let mut t = self.table.lock().unwrap();
        if t.closed || !t.idle[1 - self.team] || t.following.is_some()
            || !matches!(t.state, State::Offered | State::Running) { return None }
        let last = t.loan.as_ref().expect("active loan");
        assert_eq!((last.piece, last.held.home), (previous, self.team));
        let p = issue();
        assert_eq!((p.chat, p.slot, p.from), (last.held.chat, last.held.slot, last.held.through));
        let held = Held { through: p.from.plus(p.rows), ..last.held };
        self.wake(&mut t, piece, &p);
        t.following = Some((State::Free.step(Change::Book).unwrap(), Loan { held, piece, prompt: Some(p.clone()) }));
        if desk::relay::tracing() {
            eprintln!("relay ahead team {} from {} rows {}", self.team, p.from.0, p.rows.0);
        }
        Some(p)
    }

    fn leave(&self, chat: ChatNo) {
        let mut t = self.table.lock().unwrap();
        let mine = |h: Held| h.home == self.team && h.chat == chat;
        if t.last.is_some_and(mine) { t.last = None }
        if t.loan.as_ref().is_some_and(|loan| mine(loan.held)) {
            t.change(Change::Leave);
            if let Some((state, _)) = &mut t.following {
                *state = state.step(Change::Leave).expect("draining following loan");
            }
            if desk::relay::tracing() {
                eprintln!("relay drain team {} after departure", self.team);
            }
        }
    }

    fn returned(&self, piece: PieceNo) {
        let mut t = self.table.lock().unwrap();
        let loan = t.loan.take().expect("return without a loan");
        assert_eq!((self.team, piece), (loan.held.home, loan.piece));
        t.last = (t.state == State::Running).then_some(loan.held);
        t.change(Change::Return);
        if let Some((state, next)) = t.following.take() {
            t.state = state;
            t.loan = Some(next);
        }
        if desk::relay::tracing() {
            eprintln!("relay home piece {} verified through {}", piece.0, loan.held.through.0);
            if t.state == State::Free { eprintln!("relay free team {}", self.team) }
        }
    }
}

impl Seat {
    // A look wakes an idle desk without opening a second client or chat.
    fn wake(&self, t: &mut Table, piece: PieceNo, p: &Prompt) {
        let question = Question {
            prompt: p.words.clone(), most: Rows(1), ends: Arc::default(), draw: desk::Draw::Greedy, more: None,
        };
        let (reply, _) = sync_channel(1);
        if self.next.send(Event::Look { question, reply }).is_err() {
            t.change(Change::Fail);
            panic!("lending desk disconnected before accepting {piece:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use desk::{Ask, Batching, Desk, Drafts, Order, Pass, Said, Settings, Window};
    use units::{StageNo, Time, Word};

    fn ask(d: &mut Desk<Batching>, n: u32, start: u32) -> ChatNo {
        let question = Question {
            prompt: (start..start + n).map(Word).collect(), most: Rows(2),
            ends: Arc::default(), draw: desk::Draw::Greedy, more: None,
        };
        d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap()
    }

    fn word() -> Said {
        Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }
    }

    #[test]
    fn one_prefix_ahead_across_the_window_wrap_even_when_both_orders_are_cancelled() {
        for stop in [None, Some(0), Some(6)] {
            let (tx, _inbox) = std::sync::mpsc::channel();
            let table = Arc::new(Mutex::new(Table {
                idle: [true; 2], state: State::Free, loan: None, following: None, last: None, closed: false,
            }));
            let [mut home, mut helper] = [0, 1].map(|team| {
                let port = Port::new(24, 52, Rows(4096));
                port.connect(Arc::new(Seat { team, table: table.clone(), next: tx.clone() }));
                let plan = Batching {
                    company: vec![], common: 8192,
                    window: Window::Paged { pages: 1153, rows: Rows(2048) },
                    drafts: vec![Rows(0)], read: vec![port.with(Pass::new(8192, 100))],
                    write: vec![Pass::new(64, 10)], mixed: false, max_wait: Time(120),
                };
                Desk::new(plan, Settings { slots: 1, longest: Pos(131072), company_us: 0 })
            });
            let chat = ask(&mut home, 119846, 0);
            let mut first = home.next(Time(0)).unwrap();
            for n in 0..15 {
                let ahead = home.next(Time(0));
                assert_eq!(ahead.is_some(), n < 14, "at desk pass {n}");
                assert!(home.next(Time(0)).is_none(), "third pass before a receipt");
                let Order::Part { work, .. } = &first else { panic!("dropped the loan") };
                let p = &work[0].as_ref().unwrap().chunk;
                assert_eq!(p.from, Pos(n * 8192));
                assert_eq!(p.rows, Rows(if n == 14 { 5158 } else { 8192 }));
                // No cached opening here. Adjacent physical pages in a
                // recycled window must still form one copy per plane.
                assert!(p.pages.window.add.windows(2).all(|w| w[0].0 < w[1].0),
                    "recycled pages scattered at row {}", p.from.0);
                if stop == Some(n) { assert!(home.leave(chat)) }
                let second = helper.next(Time(0)).unwrap();
                let Order::Part { work, .. } = &second else { panic!("lost lender") };
                assert_eq!(work[1].as_ref().unwrap().chunk.from, p.from);
                helper.done(second.piece(), vec![]);
                if stop == Some(n) {
                    // Both orders were already issued. The lender can take
                    // the second even before the first home receipt arrives.
                    let more = helper.next(Time(0)).unwrap();
                    helper.done(more.piece(), vec![]);
                    home.done(first.piece(), vec![]);
                    home.done(ahead.unwrap().piece(), vec![]);
                    assert!(home.is_idle() && helper.is_idle());
                    assert_eq!(table.lock().unwrap().state, State::Free);
                    break;
                }
                if n == 14 {
                    assert_eq!(home.done(first.piece(), vec![word()])[0].chat, chat);
                    assert!(matches!(home.next(Time(0)), Some(Order::Write { .. })));
                    break;
                }
                assert!(home.done(first.piece(), vec![]).is_empty());
                first = ahead.unwrap();
            }
        }
    }

    #[test]
    fn a_last_pass_still_belongs_to_home() {
        let (tx, _inbox) = std::sync::mpsc::channel();
        let table = Arc::new(Mutex::new(Table {
            idle: [true; 2], state: State::Free, loan: None, following: None, last: None, closed: false,
        }));
        let mut desks = [0, 1].map(|team| {
            let port = Port::new(24, 52, Rows(4096));
            port.connect(Arc::new(Seat { team, table: table.clone(), next: tx.clone() }));
            let plan = Batching {
                company: vec![], common: 2048,
                window: Window::Paged { pages: 1024, rows: Rows(2048) },
                drafts: vec![Rows(0)], read: vec![port.with(Pass::new(8192, 100))],
                write: vec![Pass::new(64, 10)], mixed: false, max_wait: Time(120),
            };
            Desk::new(plan, Settings { slots: 1, longest: Pos(32000), company_us: 0 })
        });
        let chat = ask(&mut desks[0], 8136, 0);
        let front = desks[0].next(Time(0)).unwrap();
        let back = desks[1].next(Time(0)).unwrap();
        assert_eq!(front.answers(), [chat]);
        assert!(back.answers().is_empty());
        assert!(desks[1].done(back.piece(), vec![]).is_empty());
        assert_eq!(desks[0].done(front.piece(), vec![word()])[0].chat, chat);
        assert!(desks[1].is_idle());
        let last = desks[0].next(Time(1)).unwrap();
        desks[0].done(last.piece(), vec![word()]);
        let mut prompt: Vec<_> = (20000..28136).map(Word).collect();
        prompt[0] = Word(0);
        let question = Question {
            prompt: prompt.into(), most: Rows(1), ends: Arc::default(), draw: desk::Draw::Greedy, more: None,
        };
        desks[0].arrive(Ask { question, alone: false, every_row: false }, Time(2)).unwrap();
        let Order::Part { work, .. } = desks[0].next(Time(2)).unwrap() else { panic!("lost loan on a shared BOS") };
        let p = &work[0].as_ref().unwrap().chunk;
        assert_eq!(p.from, Pos(1));
        assert!(p.pages.common.fork.is_some());
        let Order::Part { work, .. } = desks[1].next(Time(2)).unwrap() else { panic!("missing cached row") };
        assert_eq!(work[1].as_ref().unwrap().chunk.from, Pos(1));
    }

    #[test]
    fn either_desk_lends_until_a_writer_arrives() {
        for home in [0, 1] {
            for cancel in [false, true] {
                let (tx, inbox) = std::sync::mpsc::channel();
                let table = Arc::new(Mutex::new(Table {
                    idle: [true; 2], state: State::Free, loan: None, following: None, last: None, closed: false,
                }));
                let desk = |team| {
                    let port = Port::new(24, 52, Rows(1024));
                    port.connect(Arc::new(Seat { team, table: table.clone(), next: tx.clone() }));
                    let plan = Batching {
                        company: vec![], common: 2048,
                        window: Window::Paged { pages: 1024, rows: Rows(2048) },
                        drafts: vec![Rows(0); 4],
                        read: vec![Pass::new(256, 10), port.with(Pass::new(4096, 100))],
                        write: vec![Pass::new(64, 10)], mixed: false, max_wait: Time(20),
                    };
                    Desk::new(plan, Settings { slots: 4, longest: Pos(32000), company_us: 0 })
                };
                let (mut a, mut b) = (desk(home), desk(1 - home));
                let first = ask(&mut a, 16000, 0);
                for i in 0..2 {
                    let front = a.next(Time(0)).unwrap();
                    assert!(matches!(inbox.try_recv(), Ok(Event::Look { .. })));
                    let back = b.next(Time(0)).unwrap();
                    for (order, rank, range) in [(&front, 0, (0, 24)), (&back, 1, (24, 52))] {
                        let Order::Part { work, told_by, .. } = order else { panic!("missing part") };
                        assert_eq!(*told_by, StageNo(rank));
                        let w = work[rank as usize].as_ref().unwrap();
                        assert_eq!((w.first, w.end), range);
                        assert_eq!((w.chunk.from, w.chunk.rows), (Pos(i * 4096), Rows(4096)));
                        assert!(order.answers().is_empty());
                    }
                    assert!(b.next(Time(0)).is_none());
                    if i == 1 {
                        ask(&mut b, 100, 20000);
                        if cancel { assert!(a.leave(first)) }
                    }
                    b.done(back.piece(), vec![]);
                    if i == 1 {
                        let read = b.next(Time(0)).unwrap();
                        assert!(matches!(read, Order::Read { .. }));
                        b.done(read.piece(), vec![word()]);
                    }
                    assert!(a.done(front.piece(), vec![]).is_empty());
                }
                if cancel { ask(&mut a, 8136, 30000); }
                assert!(matches!(a.next(Time(0)), Some(Order::Read { .. })));
                assert!(matches!(b.next(Time(0)), Some(Order::Write { .. })));
                assert_eq!(table.lock().unwrap().state, State::Free);
                assert!(inbox.try_recv().is_err());
            }
        }
    }
}
