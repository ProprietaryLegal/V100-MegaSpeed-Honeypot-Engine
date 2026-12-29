// SPDX-License-Identifier: Apache-2.0
//! Ask through the real engine and count on the CPU. Each input word predicts its successor.
//! Build separately against the release libraries. The engine itself depends on desk.
use desk::{Batching, ChatNo, Chunk, Drafts, Order, Pass, Said, Settings, Window};
use runner::Errand;
use talk::{Draw, End, Engine, Facts, News, Question};
use units::{CardNo, Pos, Rows, Time, Word};
use watch::Watch;

fn main() {
    // Two prompts of 16 and 1,024 more rows apiece consume all 130 pages.
    // The first answer word does not consume an input row until the next pass.
    let plan = Batching {
        company: vec![],
        common: 130,
        window: Window::Paged { pages: 8, rows: Rows(16) },
        drafts: vec![Rows(0); 2],
        read: vec![Pass::new(16, 10)],
        write: vec![Pass::new(2, 10)],
        mixed: false,
        max_wait: Time(100),
    };
    let settings = Settings { slots: 2, longest: Pos(2080), company_us: 0 };
    let facts = Facts { name: "counting".into(), longest: settings.longest, words: 10000 };
    let watch = Watch::without_end(1.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap());
    let (orders, card) = std::sync::mpsc::channel();
    let (engine, teller, work) = engine::open(facts, plan, settings, vec![orders], watch);
    let worker = std::thread::spawn(move || work.run());
    // Both questions reach the desk before any completion.
    let clients = [1, 2001].map(|first| {
        let question =
            Question { more: None, prompt: (first..first + 16).map(Word).collect(), most: Rows(1100), ends: [Word(0)].into(), draw: Draw::Greedy };
        (first, engine.ask(question).unwrap())
    });
    drop(engine);

    let mut starts = vec![];
    let count = |last: Word| Said { logs: None, words: vec![Word(last.0 + 1)], drafts: Drafts::default() };
    for errand in card {
        let Errand::Order(order, clock) = errand else { panic!("unexpected probe") };
        let answers = match &*order {
            Order::Read { chunks, .. } => chunks
                .iter()
                .filter_map(|chunk| {
                    let Chunk::Read(p) = chunk else { panic!("unexpected mixed pass") };
                    if p.start.is_some() {
                        starts.push((p.chat, p.words.len()));
                    }
                    p.last.map(|_| count(*p.words.last().unwrap()))
                })
                .collect(),
            Order::Write { rounds, .. } => rounds.iter().map(|r| count(r.words[0])).collect(),
            Order::Part { .. } => panic!("unexpected pipeline"),
        };
        clock.done(CardNo(0), clock.number()).unwrap();
        teller.done(order.piece(), answers);
    }
    worker.join().unwrap();
    assert_eq!(starts, [(ChatNo(1), 16), (ChatNo(2), 16), (ChatNo(2), 1041)]);
    for (first, answer) in clients {
        let mut news = answer.news.into_iter();
        assert!(matches!(news.next(), Some(News::Read { known: Rows(0) })));
        for expected in first + 16..first + 1116 {
            let Some(News::Words(words)) = news.next() else { panic!("expected word {expected}") };
            assert_eq!(words, [Word(expected)]);
        }
        assert!(matches!(news.next(), Some(News::End(End::Length))));
        assert!(news.next().is_none());
    }
    println!("Two answers of 1,100 words. Only chat 2 restarted after word 1,025. Each client got one start and one end.");
}
