// SPDX-License-Identifier: Apache-2.0
//! What a full pool of windows still knows. The sizes are those of Muse: a window is 2,048 words, 128 pages of 16, and a pass reads up to 4,096.
use desk::*;

const WINDOW: u32 = 2048;
const PASS: u32 = 4096;
/// Behind an answer nobody reads or writes the last word.
const LAST: Word = Word(7);

struct Served(Desk<Batching>);

impl Served {
    fn new(windows: u32) -> Self {
        let plan = Batching {
            company: vec![],
            common: 60_000,
            window: Window::Paged { pages: windows, rows: Rows(WINDOW) },
            mixed: false,
            read: vec![Pass::new(PASS, 1_000)],
            write: vec![Pass::new(64, 40)],
            max_wait: Time(600_000),
            drafts: vec![Rows(7); 16],
        };
        Self(Desk::new(plan, Settings { slots: 16, longest: Pos(700_000), company_us: 0 }))
    }

    /// Asks and has it answered with these words. The words that were known.
    fn ask(&mut self, prompt: &[Word], answer: &[Word]) -> u32 {
        let question = Question { more: None, prompt: prompt.into(), most: Rows(answer.len() as u32), ends: [Word(0)].into(), draw: Draw::Greedy };
        self.0.arrive(Ask { question, alone: false, every_row: false }, Time(0)).expect("a chat that fits");
        let (mut from, mut said) = (None, 0);
        while !self.0.is_idle() {
            let order = self.0.next(Time(0)).expect("somebody can go on");
            self.0.tidy(); // as the engine does while the cards work
            if let Order::Read { chunks, .. } = &order {
                let [Chunk::Read(prompt)] = &chunks[..] else { panic!("one chat reads") };
                from.get_or_insert(prompt.from.0);
            }
            let words = (0..order.answers().len()).map(|_| {
                said += 1;
                Said { words: vec![answer[said - 1]], logs: None, drafts: Drafts { chances: vec![], words: vec![], parents: vec![] } }
            }).collect();
            self.0.done(order.piece(), words);
        }
        from.expect("a prompt is read")
    }

    /// So many words of a question are known, by what the desk says when several engines ask who knows it best.
    fn knows(&self, prompt: &[Word]) -> u32 {
        self.0.look(&Question { more: None, prompt: prompt.into(), most: Rows(1), ends: [Word(0)].into(), draw: Draw::Greedy }).known.0
    }
}

/// A text of its own: no two begin with the same word.
fn text(number: u32, words: u32) -> Vec<Word> {
    (0..words).map(|i| Word(100 + (number * 7_919 + i * (number % 97 + 1)) % 190_000)).collect()
}

fn with(text: &[Word], more: &[Word]) -> Vec<Word> {
    [text, more].concat()
}

/// Ten people have talked, 5,000 words each, when somebody else reads 100,000 words. Whoever of the ten comes back finds the end of the talk, as many as there is room for,
/// and those who were there last.
#[test]
fn a_long_read_leaves_the_ends_of_other_talks() {
    // The long text's own window and pass, and what lies ready for the next pass: 128 + 1, 256, and 256 + 64 or an eighth of the pool.
    let room = |pages: u32| (pages - 129 - 256 - (256 + 64).min(pages / 8)) / 129;
    for (pages, long) in [(60 * 130 + 256, 100_000), (60 * 130 + 256, 200_000), (1_600, 100_000), (1_000, 100_000)] {
        let mut served = Served::new(pages);
        for talk in 0..10 {
            assert_eq!(served.ask(&text(talk, 5_000), &[LAST]), 0);
        }
        served.ask(&text(50, long), &[LAST]);
        let known: Vec<_> = (0..10).map(|talk| served.knows(&with(&text(talk, 5_000), &text(99, 100)))).collect();
        let gone = known.iter().filter(|known| **known == 0).count();
        assert!(10 - gone >= room(pages).min(10) as usize, "{pages} pages have room for {}: {known:?}", room(pages));
        assert!(known.iter().enumerate().all(|(talk, known)| *known == if talk < gone { 0 } else { 5_000 }), "who talked last is known: {known:?}");
    }
}

/// A question about a document, then somebody reads 100,000 words, then another question about the document.
#[test]
fn a_shared_beginning_is_kept_like_an_end() {
    let mut served = Served::new(1_600);
    let document = text(1, 6_400); // 400 whole pages
    assert_eq!(served.ask(&with(&document, &text(2, 3_000)), &[LAST]), 0);
    assert_eq!(served.ask(&with(&document, &text(3, 3_000)), &[LAST]), 6_400);
    served.ask(&text(50, 100_000), &[LAST]);
    assert_eq!(served.knows(&with(&document, &text(4, 3_000))), 6_400);
}

/// The model thought for 3,000 words, and the client sends only what it said: the next question goes on from the end of the last.
#[test]
fn the_end_of_the_last_question_is_kept_behind_a_long_answer() {
    let mut served = Served::new(1_600);
    let (question, thoughts) = (text(1, 5_000), text(2, 3_000));
    assert_eq!(served.ask(&question, &thoughts), 0);
    served.ask(&text(50, 100_000), &[LAST]);
    let next = with(&question, &text(3, 400));
    assert_eq!(served.ask(&next, &[LAST]), 5_000);
    // One who sends everything back goes on from the end of the answer. Its last word was never read.
    assert_eq!(served.knows(&with(&with(&question, &thoughts), &text(4, 100))), 7_999);
    // Now the talk goes on behind the shorter form. The end of that answer is no better than any middle, the end of the last question is.
    served.ask(&text(51, 100_000), &[LAST]);
    assert_eq!(served.knows(&with(&with(&question, &thoughts), &text(4, 100))), 0);
    assert_eq!(served.knows(&with(&next, &text(5, 400))), 5_400);
}

/// One agent asks forty times, each time 3,000 words longer. Of all its turns only the last counts as an end, so it takes nobody's place.
#[test]
fn an_agent_does_not_push_others_out() {
    let mut served = Served::new(1_600);
    served.ask(&text(1, 5_000), &[LAST]);
    let mut talk = text(2, 4_000);
    for turn in 0..40 {
        let known = served.ask(&talk, &text(100 + turn, 40));
        assert_eq!(known, if turn == 0 { 0 } else { talk.len() as u32 - 3_000 });
        talk.extend(text(200 + turn, 3_000));
    }
    assert_eq!(served.knows(&with(&text(1, 5_000), &text(3, 100))), 5_000);
}
