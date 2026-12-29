// SPDX-License-Identifier: Apache-2.0
//! Exercise the real inbox and watch with a completion deliberately held back.
use desk::{Batching, Drafts, Pass, Said, Settings, Window};
use runner::Errand;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::{Duration, Instant};
use talk::{Draw, End, Engine, Facts, Health, News, Question};
use units::{CardNo, Pos, Rows, Time, Word};
use watch::{Phase, Watch};

const WAIT: Duration = Duration::from_secs(2);
/// A desk that sleeps while the cards work finds a fault so soon at the latest: 50 ms, and what a busy machine adds.
const SOON: Duration = Duration::from_millis(500);
const CARD: CardNo = CardNo(0);

enum Case {
    Close,
    Stale,
    Late,
}

fn exercise(case: Case, watch: Watch) {
    let (send, card) = channel();
    let plan = Batching {
        company: vec![],
        common: 4,
        window: Window::Paged { pages: 4, rows: Rows(2048) },
        drafts: vec![Rows(0)],
        read: vec![Pass::new(8, 1)],
        write: vec![Pass::new(1, 1)],
        mixed: false,
        max_wait: Time(100),
    };
    let facts = Facts { name: "muse".into(), longest: Pos(64), words: 202048 };
    let settings = Settings { slots: 1, longest: facts.longest, company_us: 0 };
    let (engine, teller, work) = engine::open(facts, plan, settings, vec![send], watch.clone());
    let thread = std::thread::spawn(move || work.run());
    let Errand::Probe(probe) = card.recv_timeout(WAIT).unwrap() else { panic!("no idle probe") };
    let ask = |word| engine.ask(Question { more: None, prompt: vec![Word(word)].into(), most: Rows(2), ends: [].into(), draw: Draw::Greedy }).unwrap();
    let first = ask(41);
    let Errand::Order(read, opening) = card.recv_timeout(WAIT).unwrap() else { panic!("missing prompt") };
    assert_eq!(engine.health(), Health::Starting);
    probe.done(CARD, probe.number()).unwrap();
    assert_eq!(engine.health(), Health::Well);
    assert!(first.news.try_recv().is_err());
    let say = |piece, word| teller.done(piece, vec![Said { logs: None, words: vec![Word(word)], drafts: Drafts::default() }]);
    opening.done(CARD, opening.number()).unwrap();
    say(read.piece(), 42);
    let Errand::Order(write, next) = card.recv_timeout(WAIT).unwrap() else { panic!("missing continuation") };
    assert_eq!(first.news.recv_timeout(WAIT).unwrap(), News::Read { known: Rows(0) });
    assert_eq!(first.news.recv_timeout(WAIT).unwrap(), News::Words(vec![Word(42)]));
    match case {
        Case::Close => {
            drop(engine);
            next.done(CARD, next.number()).unwrap();
            say(write.piece(), 43);
            assert_eq!(first.news.recv_timeout(WAIT).unwrap(), News::Words(vec![Word(43)]));
            assert_eq!(first.news.recv_timeout(WAIT).unwrap(), News::End(End::Length));
        }
        Case::Stale | Case::Late => {
            let waiting = ask(500);
            drop(engine);
            // the card works, the desk has nothing to do and goes to sleep: the fault finds it in the middle of that
            std::thread::sleep(Duration::from_millis(5));
            let fault = Instant::now();
            match case {
                Case::Stale => assert!(next.done(CARD, opening.number()).is_err()),
                Case::Late => {
                    next.step(CARD, "readback", Duration::from_millis(10)).unwrap();
                    std::thread::sleep(Duration::from_millis(20));
                    assert!(next.done(CARD, next.number()).is_err());
                }
                Case::Close => unreachable!(),
            }
            let why = watch.phase().unwrap_err();
            assert!(why.contains(if matches!(case, Case::Late) { "readback late" } else { "returned round 2, expected 3" }), "{why}");
            assert_eq!(waiting.news.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
            assert!(matches!(card.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected)));
            assert!(fault.elapsed() < SOON, "the desk ended {:?} after the fault", fault.elapsed());
        }
    }
    assert_eq!(first.news.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
    assert!(matches!(card.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected)), "desk still waiting for a reply after termination");
    thread.join().unwrap();
    // an end in order is no fault
    assert_eq!(matches!(watch.phase(), Ok(Phase::Ending)), matches!(case, Case::Close));
}

fn local(case: Case) {
    exercise(case, Watch::without_end(1.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap()));
}

#[test]
fn close_drains_the_current_answer() {
    local(Case::Close);
}

#[test]
fn stale_closes_both_clients() {
    local(Case::Stale);
}

#[test]
fn late_closes_both_clients() {
    local(Case::Late);
}

// Watch::start owns process exit. Keep the parent outside its panic hook.
#[test]
fn faults_end_the_process_with_one_reason() {
    const ENV: &str = "HONEYPOT_FLIGHT_CHILD";
    if let Ok(cause) = std::env::var(ENV) {
        let watch = Watch::start(1.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap(), WAIT).unwrap();
        exercise(if cause == "late" { Case::Late } else { Case::Stale }, watch);
        std::thread::park();
        panic!("watch let the process continue");
    }
    for (case, code, reason) in [("late", 70, "card 0 order 2 round 3 step readback late"), ("stale", 74, "returned round 2, expected 3")] {
        let output = std::process::Command::new("timeout")
            .arg("5")
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "faults_end_the_process_with_one_reason", "--nocapture"])
            .env(ENV, case)
            .output()
            .unwrap();
        let err = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(code), "{err}");
        assert_eq!(err.matches("HONEYPOT-FAULT ").count(), 1, "{err}");
        assert!(err.contains(reason), "{err}");
    }
}
