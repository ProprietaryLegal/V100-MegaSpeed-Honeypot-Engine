// SPDX-License-Identifier: Apache-2.0
//! Hold one card back while the desk gets the order to end.
use desk::{Batching, Drafts, HostPool, Pass, Said, Settings, StorePlan, Window};
use runner::PageErrand;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;
use talk::{Draw, End, Engine, Facts, News, Question, Refusal};
use units::{CardNo, Pos, Rows, Time, Word};
use watch::{Phase, Watch};

const WAIT: Duration = Duration::from_secs(2);

fn exercise(n: u8, spoil: bool) {
    let watch = Watch::without_end(n.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap());
    let plan = Batching {
        company: vec![],
        common: 4,
        window: Window::Paged { pages: 4, rows: Rows(16) },
        drafts: vec![Rows(0)],
        read: vec![Pass::new(16, 1000)],
        write: vec![Pass::new(1, 10)],
        mixed: false,
        max_wait: Time(2000),
    };
    let pool = HostPool { pages: 8, copy: Time(10) };
    let store = StorePlan { cards: n, common: pool, window: pool, setup: Time(1) };
    let settings = Settings { slots: 1, longest: Pos(64), company_us: 0 };
    let facts = Facts { name: "muse".into(), longest: settings.longest, words: 202048 };
    let (send, cards): (Vec<_>, Vec<_>) = (0..n).map(|_| channel()).unzip();
    let (engine, teller, work) = engine::open_stored(facts, plan, settings, send, watch.clone(), store, None).unwrap();
    let thread = std::thread::spawn(move || work.run());
    let receive = |rank: u8| cards[rank as usize].recv_timeout(WAIT).unwrap();
    for rank in 0..n {
        let PageErrand::Probe(w) = receive(rank) else { panic!("missing probe") };
        w.done(CardNo(rank), w.number()).unwrap();
    }
    let ask = || engine.ask(Question { prompt: (100..115).map(Word).collect(), most: Rows(1), ends: [].into(), draw: Draw::Greedy, more: None });
    let client = ask().unwrap();
    for rank in 0..n {
        let PageErrand::Pass(order, w) = receive(rank) else { panic!("missing read") };
        w.done(CardNo(rank), w.number()).unwrap();
        if rank == 0 {
            teller.done(order.piece(), vec![Said { words: vec![Word(115)], logs: None, drafts: Drafts::default() }]);
        } else {
            if rank + 1 == n {
                // Rank zero has spoken. Even the read notification must wait for the last fault check.
                assert!(matches!(client.news.recv_timeout(Duration::from_millis(20)), Err(RecvTimeoutError::Timeout)));
            }
            teller.report(runner::Receipt::Checked(order.piece()));
        }
    }
    assert_eq!(client.news.recv_timeout(WAIT).unwrap(), News::Read { known: Rows(0) });
    assert_eq!(client.news.recv_timeout(WAIT).unwrap(), News::Words(vec![Word(115)]));
    assert_eq!(client.news.recv_timeout(WAIT).unwrap(), News::End(End::Length));
    for rank in (1..n).rev() {
        let PageErrand::Save(t, w) = receive(rank) else { panic!("missing save") };
        assert_eq!(t.pages.len(), 2);
        assert!(t.pages.iter().all(|p| p.rows == Rows(15)));
        w.done(CardNo(rank), w.number()).unwrap();
        teller.copied(t.piece, CardNo(rank));
    }
    let PageErrand::Save(t, last) = receive(0) else { panic!("missing last save") };
    engine.end();
    // An inbox barrier. Admissions have stopped even though this save has not.
    assert!(matches!(ask(), Err(Refusal::Ending)));
    assert!(matches!(watch.phase(), Ok(Phase::Well { .. })));
    if spoil {
        last.step(CardNo(0), "last save", Duration::from_millis(10)).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        assert!(last.done(CardNo(0), last.number()).is_err());
        assert!(watch.phase().unwrap_err().contains("last save late"));
    } else {
        last.done(CardNo(0), last.number()).unwrap();
        teller.copied(t.piece, CardNo(0));
    }
    for card in cards {
        assert!(matches!(card.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected)));
    }
    thread.join().unwrap();
    assert_eq!(matches!(watch.phase(), Ok(Phase::Ending)), !spoil);
}

#[test]
fn all_ranks_finish_the_last_save_before_exit() {
    for n in [2, 4] {
        exercise(n, false);
        exercise(n, true);
    }
}
