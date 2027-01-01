// SPDX-License-Identifier: Apache-2.0
//! The desk's thread. Everything that happens comes to it through one inbox: a question, a client that went, a piece that the cards have done. After each of them
//! it asks the desk what goes next and gives the orders to every card in the same sequence. For each order the watch has a clock running.
//!
//! ```text
//! door --Question--> inbox --> desk --Order--> card threads
//! door <--News------ this thread <-- inbox <--Said-- the first card's thread
//! ```

mod teams;
pub mod times;

use desk::{Ask, Command, Desk, Drafts, Finish, Got, Look, Model, Order, Rehearsal, Said, Settings, Snapshot, Verified};
use runner::{Archive, Errand, PageErrand, Receipt, Turn};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError, channel, sync_channel};
use std::time::{Duration, Instant};
use talk::{Answer, End, Facts, Health, News, Question, Refusal};
pub use teams::Teams;
use units::{CardNo, ChatNo, PieceNo, Pos, Rows, Time};
use watch::{Idle, Watch, Writer};

/// Behind one event the next often comes within this time: what the other cards say, a question behind an answer. It sleeps only after that. The first card wakes it before
/// the end of a round.
const AWAKE: Duration = Duration::from_micros(100);
/// So long it sleeps at most while the cards work, for nobody tells it of a fault.
const NAP: Duration = Duration::from_millis(50);

/// So many orders can be under way at the same time. Several boards may have a round for each chat in line, two orders more, one that is only a guess and one that shows
/// life.
pub const UNDER_WAY: usize = u8::MAX as usize + 4;

enum Event {
    Copied(PieceNo, CardNo),
    Look { question: Question, reply: SyncSender<Look> },
    Asked { question: Question, verified: Verified, reply: SyncSender<Result<Answer, Refusal>> },
    Gone(ChatNo),
    /// The next answer of the cards is near. A card's thread said so then.
    Soon(Instant),
    Said(PieceNo, Vec<Said>),
    Checked(PieceNo),
    /// Nobody can ask any more: the answers that are open are still given.
    Closed,
    /// The program is to end: nobody is answered any more.
    End,
}

trait Verifier: Send + Sync {
    fn verify(&self, words: &[units::Word]) -> Verified;
}

type SharedVerifier = Arc<Mutex<Arc<dyn Verifier>>>;

impl<M: Model + Clone + Send + Sync + 'static> Verifier for Snapshot<M>
where
    M::Memory: Send + Sync + 'static,
{
    fn verify(&self, words: &[units::Word]) -> Verified {
        Snapshot::verify(self, words)
    }
}

/// What the door sees. When it goes the desk's thread gives the answers that are open and ends.
pub struct Running {
    facts: Facts,
    inbox: Sender<Event>,
    watch: Watch,
    verifier: Option<SharedVerifier>,
}

impl Running {
    /// What this question would meet here. The sender goes without a word after a fault.
    fn look(&self, question: &Question) -> Receiver<Look> {
        let (reply, look) = sync_channel(1);
        let _ = self.inbox.send(Event::Look { question: question.clone(), reply });
        look
    }

    /// The engine ends when the cards have done the orders under way. Answers that are open stop, and nothing is taken any more.
    pub fn end(&self) {
        // after a fault the desk's thread has ended before
        let _ = self.inbox.send(Event::End);
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        // after a fault the desk's thread has ended before
        let _ = self.inbox.send(Event::Closed);
    }
}

/// With this a card's thread says that its part of a piece is done.
#[derive(Clone)]
pub struct Teller(Sender<Event>);

impl Teller {
    pub fn copied(&self, piece: PieceNo, rank: CardNo) {
        let _ = self.0.send(Event::Copied(piece, rank));
    }

    /// Nobody hears it after the engine has ended; then the program is ending, too.
    pub fn done(&self, piece: PieceNo, said: Vec<Said>) {
        self.report(Receipt::Answer(piece, said));
    }

    pub fn report(&self, receipt: Receipt) {
        let _ = self.0.send(match receipt {
            Receipt::Soon => Event::Soon(Instant::now()),
            Receipt::Answer(piece, said) => Event::Said(piece, said),
            Receipt::Checked(piece) => Event::Checked(piece),
        });
    }
}

/// An order the cards have not done yet. A watch round rejects duplicate replies from a rank before they reach
/// the desk. Its last reply can come from any rank, including the first.
struct Waiting {
    checked: usize,
    /// A round of writing over several boards: the first card has its words from the last board, so every card has done its part, and only that each found
    /// nothing wrong is still to come. The desk goes on with the words at once, 0.06 ms earlier (MEASURED, twelve V100s, 2026-12-29). The client gets them when
    /// all have said so.
    writes: bool,
    heard: Heard,
}

/// HONEYPOT_TRACE_LINE: when the first card had answered, when the desk had the words, and when each next round went out. Written at the end, for it takes as
/// long as what it measures.
#[derive(Default)]
struct Trace {
    answered: Duration,
    known: Duration,
    lines: Vec<String>,
}

impl Drop for Trace {
    fn drop(&mut self) {
        eprintln!("{}", self.lines.join("\n"));
    }
}

enum Heard {
    Nothing,
    /// What the first card said.
    Said(Vec<Said>),
    /// The desk knows it already, and this is for the clients.
    Known(Vec<Got>),
}

/// The desk's thread, before it runs.
pub struct Work<M: Model<Proposal = Drafts>> {
    desk: Desk<M>,
    rehearsal: Option<Rehearsal<M>>,
    /// An answer is near, and nothing has been rehearsed for it yet.
    rehearse: bool,
    longest: Pos,
    cards: Cards,
    watch: Watch,
    inbox: Receiver<Event>,
    /// For the answers it gives out: each tells the inbox when nobody listens any more.
    back: Sender<Event>,
    open: HashMap<ChatNo, Open>,
    /// Orders the cards have not done yet.
    under_way: usize,
    waiting: HashMap<PieceNo, Waiting>,
    /// So many answers are near: the cards that will give them look for the end of their rounds, and it is worth looking for the answers, too.
    near: usize,
    turn: Turn,
    /// No question comes, or none is taken, any more.
    closed: bool,
    trace: Option<Trace>,
    /// Published read-only slot snapshot for off-thread prefix lookup on staged desks.
    snapshot: Option<(Arc<Snapshot<M>>, SharedVerifier)>,
}

enum Cards {
    Plain(Vec<Sender<Errand>>),
    Stored(Vec<Sender<PageErrand>>, Option<Arc<Archive>>),
}

impl Cards {
    fn len(&self) -> usize {
        match self {
            Self::Plain(cards) => cards.len(),
            Self::Stored(cards, _) => cards.len(),
        }
    }

    fn probe(&self, round: watch::Round) -> bool {
        match self {
            Self::Plain(cards) => cards.iter().all(|c| c.send(Errand::Probe(round.clone())).is_ok()),
            Self::Stored(cards, _) => cards.iter().all(|c| c.send(PageErrand::Probe(round.clone())).is_ok()),
        }
    }
}

/// A chat somebody listens to.
struct Open {
    news: Writer,
    known: Rows,
    read: bool,
}

/// `cards`: where the errands for each card go.
pub fn open<M: Model<Proposal = Drafts> + Clone + Send + Sync + 'static>(facts: Facts, model: M, settings: Settings, cards: Vec<Sender<Errand>>, watch: Watch) -> (Running, Teller, Work<M>)
where
    M::Memory: Send + Sync + 'static,
{
    begin(facts, Rehearsal::new(model.clone(), settings), Desk::new(model, settings), settings, Cards::Plain(cards), watch)
}

pub fn open_stored<M: Model<Proposal = Drafts> + Clone + Send + Sync + 'static>(
    facts: Facts, model: M, settings: Settings, cards: Vec<Sender<PageErrand>>, watch: Watch,
    plan: desk::StorePlan, archive: Option<Arc<Archive>>,
) -> Result<(Running, Teller, Work<M>), String>
where
    M::Memory: Send + Sync + 'static,
{
    assert_eq!(cards.len(), usize::from(plan.cards));
    let rehearsal = Rehearsal::new(model.clone(), settings);
    let mut desk = Desk::new(model, settings).with_store(plan);
    if let Some(disk) = &archive {
        desk = desk.restore(&disk.take_starts())?;
    }
    Ok(begin(facts, rehearsal, desk, settings, Cards::Stored(cards, archive), watch))
}

fn begin<M: Model<Proposal = Drafts> + Clone + Send + Sync + 'static>(facts: Facts, rehearsal: Option<Rehearsal<M>>, desk: Desk<M>, settings: Settings, cards: Cards, watch: Watch) -> (Running, Teller, Work<M>)
where
    M::Memory: Send + Sync + 'static,
{
    let (inbox, events) = channel();
    let (verifier, snapshot) = if matches!(cards, Cards::Stored(..)) || desk.has_books() {
        (None, None)
    } else {
        let initial = Arc::new(desk.snapshot(None));
        let shared: Arc<Mutex<Arc<dyn Verifier>>> = Arc::new(Mutex::new(initial.clone()));
        (Some(shared.clone()), Some((initial, shared)))
    };
    let running = Running { facts, inbox: inbox.clone(), watch: watch.clone(), verifier };
    let work = Work { desk, rehearsal, rehearse: false, longest: settings.longest, cards, watch, inbox: events, back: inbox.clone(), open: HashMap::new(), under_way: 0, waiting: HashMap::new(), near: 0, turn: Turn::default(), closed: false, trace: std::env::var_os("HONEYPOT_TRACE_LINE").map(|_| Default::default()), snapshot };
    (running, Teller(inbox), work)
}

impl<M: Model<Proposal = Drafts>> Work<M> {
    /// What this model writes word for word between the parts of an answer.
    pub fn with_phrases(self, phrases: desk::Phrases) -> Self {
        Self { desk: self.desk.with_phrases(phrases), ..self }
    }
}

impl talk::Engine for Running {
    fn facts(&self) -> &Facts {
        &self.facts
    }
    fn health(&self) -> Health {
        self.watch.health()
    }
    fn ask(&self, question: Question) -> Result<Answer, Refusal> {
        let verified = match &self.verifier {
            Some(slot) => {
                let snap = slot.lock().unwrap().clone();
                snap.verify(&question.prompt)
            }
            None => Verified::default(),
        };
        let (reply, answer) = sync_channel(1);
        // after a fault nobody answers, and the program ends within two seconds
        let asked = self.inbox.send(Event::Asked { question, verified, reply }).is_ok();
        asked.then(|| answer.recv().ok()).flatten().unwrap_or(Err(Refusal::Ending))
    }
}

impl<M: Model<Proposal = Drafts> + Clone + Send + Sync + 'static> Work<M>
where
    M::Memory: Send + Sync + 'static,
{
    fn refresh_snapshot(&mut self) {
        if let Some((prev, shared)) = &mut self.snapshot
            && prev.version() != self.desk.slot_version()
        {
            let next = Arc::new(self.desk.snapshot(Some(prev)));
            *prev = next.clone();
            *shared.lock().unwrap() = next;
        }
    }

    /// Ends when the door has gone and every answer is given, or when it is told to end. Or with a fault: then the watch knows of it, and the program is about
    /// to end.
    pub fn run(mut self) {
        let start = Instant::now();
        let now = || Time(start.elapsed().as_micros() as u64);
        let mut last = Instant::now();
        let overlap = !cfg!(feature = "ordinary-read") && matches!(&self.cards, Cards::Plain(cards) if matches!(cards.len(), 4 | 8 | 12));
        // A failed round closes the answers without posting a Done event.
        while !self.watch.stop().load(std::sync::atomic::Ordering::Acquire) {
            let event = if self.near > 0 || last.elapsed() < AWAKE {
                match self.inbox.try_recv() {
                    Ok(event) => event,
                    Err(TryRecvError::Empty) => {
                        if std::mem::take(&mut self.rehearse)
                            && let Some(rehearsal) = &mut self.rehearsal
                        {
                            rehearsal.round();
                        }
                        std::hint::spin_loop();
                        continue;
                    }
                    Err(TryRecvError::Disconnected) => unreachable!("this thread holds a sender of its own inbox"),
                }
            } else {
                match self.sleep() {
                    Some(Ok(event)) => event,
                    Some(Err(_)) => continue,
                    None => return,
                }
            };
            let mut gots = self.take(event, now());
            while let Some(command) = if overlap {
                self.desk.next_pipeline(now())
            } else {
                self.desk.next_command(now())
            } {
                // Behind a pass the desk is only asked for what to copy, and to plan that for a long text takes it some milliseconds.
                let tell = matches!((&command, &self.cards), (Command::Pass(_), Cards::Stored(..)));
                if !self.order(command) {
                    return;
                }
                if tell {
                    gots.drain(..).for_each(|got| self.tell(got));
                }
            }
            // The cards have work again: now there is time to tell the clients.
            for got in gots {
                self.tell(got);
            }
            self.refresh_snapshot();
            if self.under_way > 0 {
                self.desk.tidy();
            }
            if self.closed && self.open.is_empty() && self.under_way == 0 {
                if let Cards::Stored(_, Some(disk)) = &self.cards {
                    disk.freeze(self.desk.checkpoint_up_to(Archive::INDEX_LIMIT).expect("drained desk"));
                }
                // the cards' threads end when the senders of this one are gone; after a fault the watch ends the program
                drop(self.watch.end());
                return;
            }
            last = Instant::now();
        }
    }

    /// Until something happens. If nobody asks anything the cards show from time to time that they still work. None: the engine has met a fault.
    fn sleep(&self) -> Option<Result<Event, RecvTimeoutError>> {
        if self.under_way > 0 {
            return Some(self.inbox.recv_timeout(NAP));
        }
        match self.watch.idle(self.watch.late()).ok()? {
            Idle::Sleep(time) => Some(self.inbox.recv_timeout(time)),
            Idle::Busy => Some(self.inbox.recv_timeout(NAP)),
            Idle::Probe(round) => self.cards.probe(round).then_some(Err(RecvTimeoutError::Timeout)),
        }
    }

    /// What the clients are to hear of it, once the next orders have gone out.
    fn take(&mut self, event: Event, now: Time) -> Vec<Got> {
        match event {
            Event::Soon(then) => {
                self.turn.woke(then);
                self.near += 1;
                self.rehearse = true;
            }
            Event::Copied(piece, rank) => {
                self.desk.copied(piece, rank);
                self.under_way -= 1;
            }
            // whoever asked may have gone in the meantime
            Event::Look { question, reply } => drop(reply.send(self.desk.look(&question))),
            Event::Asked { reply, .. } if self.closed => drop(reply.send(Err(Refusal::Ending))),
            Event::Asked { question, verified, reply } => {
                if let Some(answer) = self.arrive(question, verified, now) {
                    drop(reply.send(answer));
                }
            }
            Event::Gone(chat) => {
                if self.open.remove(&chat).is_some() {
                    self.desk.leave(chat);
                }
            }
            Event::Said(piece, said) => return self.done(piece, Some(said)),
            Event::Checked(piece) => return self.done(piece, None),
            Event::Closed => self.closed = true,
            Event::End => {
                self.closed = true;
                for (chat, _) in self.open.drain() {
                    self.desk.leave(chat);
                }
            }
        }
        vec![]
    }

    /// A card has done its part of a piece. `said`: what came of it, if this card says it.
    fn done(&mut self, piece: PieceNo, said: Option<Vec<Said>>) -> Vec<Got> {
        let pending = self.waiting.get_mut(&piece).unwrap_or_else(|| panic!("{piece:?} is done and was not ordered"));
        pending.checked += 1;
        if let Some(said) = said {
            self.near = self.near.saturating_sub(1); // cards played by a test say nothing beforehand
            if let Some(rehearsal) = &mut self.rehearsal {
                rehearsal.heard(&said);
            }
            pending.heard = if pending.writes {
                let answered = self.trace.is_some().then(runner::clock);
                let gots = self.desk.done(piece, said);
                if let (Some(trace), Some(answered)) = (&mut self.trace, answered) {
                    (trace.answered, trace.known) = (answered, runner::clock());
                }
                Heard::Known(gots)
            } else {
                Heard::Said(said)
            };
        }
        if pending.checked < self.cards.len() {
            return vec![];
        }
        self.under_way -= 1;
        match self.waiting.remove(&piece).unwrap().heard {
            Heard::Known(gots) => gots,
            Heard::Said(said) => self.desk.done(piece, said),
            Heard::Nothing => panic!("no card reported the words"),
        }
    }

    /// None: the engine has met a fault, and nobody is answered any more.
    fn arrive(&mut self, question: Question, verified: Verified, now: Time) -> Option<Result<Answer, Refusal>> {
        let (asked, longest) = (Pos::of(question.prompt.len()), self.longest);
        if asked >= longest {
            return Some(Err(Refusal::TooLong { asked, longest }));
        }
        // an answer ends where the chat is full, however long it was asked for: so only that much room is held for it
        let most = question.most.min(longest.since(asked));
        let chat = match self.desk.arrive_verified(Ask { question: Question { most, ..question }, alone: false, every_row: false }, now, verified) {
            Ok(chat) => chat,
            Err(refusal) => return Some(Err(match refusal {
                desk::Refusal::NoPrompt => Refusal::NoPrompt,
                desk::Refusal::NoAnswerWanted => Refusal::NoAnswerWanted,
                desk::Refusal::TooLong { longest } => Refusal::TooLong { asked, longest },
                desk::Refusal::Pages { available, .. } => Refusal::TooLong { asked: asked.plus(most), longest: Pos(available * units::PAGE) },
            })),
        };
        let back = self.back.clone();
        let (news, answer) = self.watch.answer(move || drop(back.send(Event::Gone(chat)))).ok()?;
        self.open.insert(chat, Open { news, known: Rows(0), read: false });
        Some(Ok(answer))
    }

    /// False: the engine has met a fault.
    fn order(&mut self, command: Command) -> bool {
        let action = match &command {
            Command::SavePages(_) => "save pages",
            Command::LoadPages(_) => "load pages",
            Command::Pass(order) => {
                for (chat, at) in begins(order) {
                    if let Some(open) = self.open.get_mut(&chat) {
                        open.known = Rows(at.0);
                    }
                }
                "an order"
            }
        };
        let Ok(round) = self.watch.order(command.piece(), action, self.watch.late()) else { return false };
        if let (Some(trace), Command::Pass(order @ Order::Write { rounds, .. })) = (&mut self.trace, &command) {
            let [answered, known, ordered] = [trace.answered, trace.known, runner::clock()].map(|t| t.as_micros());
            let rows: u32 = rounds.iter().map(|round| round.rows.0).sum();
            trace.lines.push(format!("line-desk {} answered {answered} known {known} ordered {ordered} rows {rows}", order.piece().0));
        }
        if let Command::Pass(order) = &command {
            // With pages on the host a page can be saved as soon as its piece is done, so there it is done when every card says so.
            let writes = matches!((order, &self.cards), (Order::Write { .. } | Order::Guess { .. }, Cards::Plain(_)));
            self.waiting.insert(order.piece(), Waiting { checked: 0, writes, heard: Heard::Nothing });
        }
        match &self.cards {
            Cards::Plain(cards) => {
                let Command::Pass(order) = command else { unreachable!() };
                self.under_way += 1;
                let order = Arc::new(order);
                cards.iter().all(|card| card.send(Errand::Order(order.clone(), round.clone())).is_ok())
            }
            Cards::Stored(cards, _) => {
                self.under_way += if matches!(command, Command::Pass(_)) { 1 } else { cards.len() };
                let errand = PageErrand::new(command, round);
                cards.iter().all(|card| card.send(errand.clone()).is_ok())
            }
        }
    }

    fn tell(&mut self, Got { chat, words, logs, finish }: Got) {
        // a chat that has gone is told nothing
        let Some(open) = self.open.get_mut(&chat) else { return };
        // that nobody hears it any more comes as an event of its own
        if !std::mem::replace(&mut open.read, true) {
            let _ = open.news.send(News::Read { known: open.known });
        }
        if !words.is_empty() {
            let _ = open.news.send(logs.map_or(News::Words(words), News::Scored));
        }
        if let Some(finish) = finish {
            let _ = open.news.send(News::End(match finish {
                Finish::EndWord(word) => End::Word(word),
                Finish::Length => End::Length,
            }));
            self.open.remove(&chat);
        }
    }
}

/// The chats that begin with this order, and from where on they are read.
fn begins(order: &Order) -> impl Iterator<Item = (ChatNo, Pos)> {
    let prompts: Vec<_> = match order {
        Order::Read { chunks, .. } => chunks.iter().filter_map(|chunk| if let desk::Chunk::Read(prompt) = chunk { Some(prompt) } else { None }).collect(),
        Order::Part { work, .. } => work.iter().flatten().map(|work| &work.chunk).collect(),
        Order::Write { .. } | Order::Guess { .. } | Order::See { .. } => vec![],
    };
    prompts.into_iter().filter_map(|prompt| prompt.start.map(|start| (prompt.chat, start.at())))
}

#[cfg(test)]
mod transfer_end {
    use super::*;
    use desk::{Batching, HostPage, HostPool, Pass, SavedStart, StorePlan, Window};
    use talk::{Draw, Engine};
    use units::Word;
    use watch::Phase;

    #[test]
    fn end_waits_for_the_last_rank_and_fault_drops_pending_loads() {
        for fault in [false, true] {
            let watch = Watch::without_end(2.try_into().unwrap(), UNDER_WAY.try_into().unwrap());
            let settings = Settings { slots: 1, longest: Pos(64), company_us: 0 };
            let facts = Facts { name: "muse".into(), longest: settings.longest, words: 202048 };
            let plan = Batching {
                company: vec![],
                common: 4,
                window: Window::None,
                drafts: vec![Rows(0)],
                read: vec![Pass::new(8, 100)],
                write: vec![Pass::new(1, 1)],
                mixed: false,
                max_wait: Time(300),
            };
            let host = StorePlan {
                cards: 2,
                common: HostPool { pages: 4, copy: Time(1) },
                window: HostPool { pages: 0, copy: Time(0) },
                setup: Time(1),
            };
            let words: Vec<_> = (1..=32).map(Word).collect();
            let (tx, rx): (Vec<_>, Vec<_>) = (0..2).map(|_| channel()).unzip();
            let (engine, tell, mut work) = open_stored(facts, plan, settings, tx, watch.clone(), host, None).unwrap();
            work.desk =
                work.desk.restore(&[SavedStart { words: words.clone(), pictures: Default::default(), common: vec![HostPage(0), HostPage(1)], window: vec![] }]).unwrap();
            let thread = std::thread::spawn(move || work.run());
            let wait = Duration::from_secs(2);
            for (i, card) in rx.iter().enumerate() {
                let PageErrand::Probe(p) = card.recv_timeout(wait).unwrap() else { panic!() };
                p.done(CardNo(i as u8), p.number()).unwrap();
            }
            let answer =
                engine.ask(Question { prompt: words.into(), most: Rows(1), ends: [].into(), draw: Draw::Greedy, more: None }).unwrap();
            let PageErrand::Load(t, a) = rx[0].recv_timeout(wait).unwrap() else { panic!("expected load") };
            let PageErrand::Load(other, b) = rx[1].recv_timeout(wait).unwrap() else { panic!() };
            assert_eq!(t, other);
            a.done(CardNo(0), a.number()).unwrap();
            tell.copied(t.piece, CardNo(0));
            if fault {
                assert!(b.done(CardNo(1), watch::Number(0)).is_err());
            } else {
                engine.end();
                assert!(answer.news.recv_timeout(wait).is_err());
                assert!(!matches!(watch.phase(), Ok(Phase::Ending)));
                b.done(CardNo(1), b.number()).unwrap();
                tell.copied(t.piece, CardNo(1));
            }
            for card in rx {
                assert!(matches!(card.recv_timeout(wait), Err(RecvTimeoutError::Disconnected)));
            }
            thread.join().unwrap();
            assert_eq!(watch.phase().is_err(), fault);
            if !fault {
                assert!(matches!(watch.phase(), Ok(Phase::Ending)));
            }
        }
    }
}
