// SPDX-License-Identifier: Apache-2.0
//! The word may reach the desk before a different rank reports a fault.
use desk::{Batching, Drafts, Pass, Said, Settings, Window};
use runner::{Errand, Receipt};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::thread::JoinHandle;
use std::time::Duration;
use talk::{Answer, Draw, End, Engine, Facts, News, Question};
use units::{CardNo, Pos, Rows, Time, Word};
use watch::Watch;

const WAIT: Duration = Duration::from_secs(2);

/// An engine whose cards are played by the test. Each has shown that it works.
struct Played {
    watch: Watch,
    engine: engine::Running,
    teller: engine::Teller,
    cards: Vec<Receiver<Errand>>,
    thread: JoinHandle<()>,
}

impl Played {
    fn receive(&self, rank: u8) -> Errand {
        self.cards[rank as usize].recv_timeout(WAIT).unwrap()
    }
    fn ask(&self, first: u32, most: u32) -> Answer {
        self.engine.ask(Question { prompt: vec![Word(first)].into(), most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None }).unwrap()
    }
    fn say(&self, piece: units::PieceNo, word: u32) {
        self.teller.done(piece, vec![Said { words: vec![Word(word)], logs: None, drafts: Drafts::default() }]);
    }
}

fn play(n: u8) -> Played {
    let watch = Watch::without_end(n.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap());
    let plan = Batching {
        company: vec![],
        common: 4,
        window: Window::Paged { pages: 4, rows: Rows(2048) },
        drafts: vec![Rows(0)],
        read: vec![Pass::new(64, 100)],
        write: vec![Pass::new(64, 100)],
        mixed: false,
        max_wait: Time(1000),
    };
    let settings = Settings { slots: 1, longest: Pos(64), company_us: 0 };
    let facts = Facts { name: "muse".into(), longest: settings.longest, words: 202048 };
    let (send, cards): (Vec<_>, Vec<_>) = (0..n).map(|_| channel()).unzip();
    let (engine, teller, work) = engine::open(facts, plan, settings, send, watch.clone());
    let played = Played { watch, engine, teller, cards, thread: std::thread::spawn(move || work.run()) };
    for rank in 0..n {
        let Errand::Probe(w) = played.receive(rank) else { panic!("no probe") };
        w.done(CardNo(rank), w.number()).unwrap();
    }
    played
}

fn withhold_last(n: u8, stale: bool) {
    let played = play(n);
    let active = played.ask(100, 2);
    // The prompt completes in reverse rank order, with the answer last.
    let mut previous = None;
    for rank in (0..n).rev() {
        let Errand::Order(read, w) = played.receive(rank) else { panic!("no read") };
        w.done(CardNo(rank), w.number()).unwrap();
        previous = Some(w.number());
        if rank == 0 { played.say(read.piece(), 101) } else { played.teller.report(Receipt::Checked(read.piece())) }
    }
    assert_eq!(active.news.recv_timeout(WAIT).unwrap(), News::Read { known: Rows(0) });
    assert_eq!(active.news.recv_timeout(WAIT).unwrap(), News::Words(vec![Word(101)]));
    // The answer arrives first this time. The last rank cannot confirm it.
    for rank in 0..n - 1 {
        let Errand::Order(write, w) = played.receive(rank) else { panic!("no write") };
        w.done(CardNo(rank), w.number()).unwrap();
        if rank == 0 { played.say(write.piece(), 102) } else { played.teller.report(Receipt::Checked(write.piece())) }
    }
    let Errand::Order(_, last) = played.receive(n - 1) else { panic!("no final rank") };
    let waiting = played.ask(500, 2); // inbox barrier behind all previous receipts
    assert!(matches!(active.news.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)));
    if !stale {
        last.step(CardNo(n - 1), "last peer", Duration::from_millis(10)).unwrap();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(last.done(CardNo(n - 1), if stale { previous.unwrap() } else { last.number() }).is_err());
    let Played { watch, cards, thread, .. } = played;
    assert!(watch.phase().unwrap_err().contains(if stale { "returned round" } else { "last peer late" }));
    for answer in [active, waiting] {
        assert_eq!(answer.news.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
    }
    for card in cards {
        // The first card's word ended that answer for the desk, so the next prompt can have gone out before the fault. Nothing goes out behind it.
        assert!(std::iter::from_fn(|| card.recv_timeout(WAIT).ok()).count() <= 1);
        assert!(matches!(card.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected)));
    }
    thread.join().unwrap();
}

#[test]
fn a_bad_last_rank_withholds_the_final_word_and_end() {
    for n in [2, 4] {
        withhold_last(n, false);
        withhold_last(n, true);
    }
}

/// The next round goes to every card as soon as the first has the words. The client hears them only when every card has said that nothing is wrong. Behind a
/// prompt the next order waits for all.
#[test]
fn the_next_round_does_not_wait_for_the_last_card() {
    const N: u8 = 4;
    let played = play(N);
    let client = played.ask(100, 3);
    let orders = |what: &str| {
        (0..N).map(|rank| match played.receive(rank) {
            Errand::Order(order, w) => (order.piece(), w),
            _ => panic!("no {what} for card {rank}"),
        }).collect::<Vec<_>>()
    };
    let checked = |given: &[(units::PieceNo, watch::Round)], ranks: std::ops::Range<u8>| {
        for rank in ranks {
            let (piece, w) = &given[rank as usize];
            w.done(CardNo(rank), w.number()).unwrap();
            if rank > 0 { played.teller.report(Receipt::Checked(*piece)) }
        }
    };
    let prompt = orders("prompt");
    checked(&prompt, 0..1);
    played.say(prompt[0].0, 101);
    assert!(matches!(played.cards[0].recv_timeout(Duration::from_millis(50)), Err(RecvTimeoutError::Timeout)), "an order behind a prompt that three cards still have");
    checked(&prompt, 1..N);
    let first = orders("first round");
    assert_eq!(client.news.recv_timeout(WAIT).unwrap(), News::Read { known: Rows(0) });
    assert_eq!(client.news.recv_timeout(WAIT).unwrap(), News::Words(vec![Word(101)]));
    checked(&first, 0..1);
    played.say(first[0].0, 102);
    let second = orders("second round");
    assert!(matches!(client.news.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)), "the client heard what three cards have not confirmed");
    checked(&first, 1..N);
    assert_eq!(client.news.recv_timeout(WAIT).unwrap(), News::Words(vec![Word(102)]));
    checked(&second, 0..N);
    played.say(second[0].0, 103);
    assert_eq!(client.news.recv_timeout(WAIT).unwrap(), News::Words(vec![Word(103)]));
    assert_eq!(client.news.recv_timeout(WAIT).unwrap(), News::End(End::Length));
    let Played { engine, thread, .. } = played;
    drop(engine);
    thread.join().unwrap();
}
