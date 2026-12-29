// SPDX-License-Identifier: Apache-2.0
use desk::*;

/// One chat whose answer must be one of these. The card offers z, c and b behind the first word, with these chances.
fn constrained(choices: &[&str], chances: [f32; 3], company: Vec<Time>) -> (Round, [Word; 4]) {
    constrained_with(choices, chances, company, Rows(16), |plan| plan)
}

fn constrained_with(choices: &[&str], chances: [f32; 3], company: Vec<Time>, most: Rows, price: impl FnOnce(Batching) -> Batching) -> (Round, [Word; 4]) {
    let tok = text::Tokenizer::from_bytes(include_bytes!("../../text/tests/data/muse.json")).unwrap();
    let token = |s| {
        let [w] = tok.encode(s)[..] else { panic!("expected one word") };
        w
    };
    let [a, b, c, z] = ["a", "b", "c", "z"].map(token);
    let end = token(".");
    let form = talk::Form::start(&grammar::Words::new(&tok), &[grammar::Grammar::one_of(choices).unwrap()]);
    let plan = Batching {
        company,
        common: 4,
        window: Window::Paged { pages: 4, rows: Rows(2048) },
        drafts: vec![Rows(7)],
        read: vec![Pass::new(64, 100)],
        write: vec![Pass::new(2, 80), Pass::new(64, 100)],
        mixed: false,
        max_wait: Time(1000),
    };
    let mut desk = Desk::new(price(plan.with_copy_rows(Rows(16), Rows(8))), Settings { slots: 1, longest: Pos(64), company_us: 0 });
    // A six-word match with a continuation that the grammar forbids.
    let prompt = [vec![b; 5], vec![a], vec![z; 7], vec![b; 5]].concat();
    let question = Question {
        prompt: prompt.into(),
        most,
        ends: [end].into(),
        draw: Draw::Greedy,
        more: talk::More::new([0., 0., 1.], vec![], tok.vocab_size() as u32, Some(form), None).unwrap(),
    };
    desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let read = desk.next(Time(0)).unwrap();
    let drafts = Drafts { chances: chances.map(|c| Chance::of(c).unwrap()).to_vec(), words: vec![z, c, b], parents: vec![0, 0, 0] };
    desk.done(read.piece(), vec![Said { words: vec![a], logs: None, drafts }]);
    let Order::Write { mut rounds, .. } = desk.next(Time(0)).unwrap() else { panic!("expected tree") };
    (rounds.remove(0), [a, b, c, end])
}

#[test]
fn a_grammar_can_force_a_full_chain_past_the_tree() {
    // The read already gave the first word. The round can bring at most the rest.
    for (most, wide, expected) in [(16, 100, Rows(15)), (17, 100, Rows(16)), (17, 250, Rows(8))] {
        let (round, _) = constrained_with(&["aqzjxqzjxqzjxqzjx"], [0.5, 0.3, 0.2], vec![], Rows(most), |mut plan| {
            plan.write = vec![Pass::new(64, 100).drafting(1, &[Rows(7)], Some([10_000_000; 5]))];
            let prices = (1..=64).map(|r| Time(if r <= 8 { 100 } else { wide })).collect();
            plan.with_times(vec![prices]).unwrap()
        });
        // Sixteen certain words beat eight at equal price. They lose when the price more than doubles.
        assert_eq!(round.rows, expected);
        assert!(round.parents.is_empty());
    }
}

#[test]
fn forced_suffix_cannot_push_a_tree_past_its_mask() {
    let (round, [a, b, c, _]) = constrained(&["abqqqqqqqqqqqqqqq", "acqqqqqqqqqqqqqqq"], [0.5, 0.3, 0.2], vec![]);
    assert_eq!(&round.words[..3], &[a, c, b]);
    assert_eq!(round.rows, Rows(8));
    assert_eq!(round.parents, [0, 0, 2, 3, 4, 5, 6]);
}

#[test]
fn a_prompt_copy_cannot_replace_a_pruned_tree() {
    let (round, [a, b, c, end]) = constrained(&["ab", "ac"], [0.5, 0.3, 0.2], vec![]);
    assert_eq!(round.words, [a, c, b]);
    assert_eq!(round.parents, [0, 0]);
    for row in &round.scores[1..] {
        let bits = row.allowed.as_ref().unwrap();
        assert_eq!(bits.iter().map(|i| i.count_ones()).sum::<u32>(), 1);
        assert_eq!(bits[end.0 as usize / 64], 1 << (end.0 % 64));
    }
}

#[test]
fn a_form_leaves_the_other_drafts_their_chances_and_a_certain_word_that_of_its_parent() {
    // z is no answer. Rounds of two rows take 80, longer ones 100. Behind a comes c with .3 or b with .1: 1.3 words in 80 beat 1.4 in 100.
    let choices = ["ab", "ac"];
    let (round, [a, b, c, _]) = constrained(&choices, [0.5, 0.3, 0.1], vec![Time(0)]);
    assert_eq!(round.words, [a, c]);
    // With .5 and .45 it is 1.5 in 80 against 1.95 in 100.
    let (round, _) = constrained(&choices, [0.5, 0.5, 0.45], vec![Time(0)]);
    assert_eq!(round.words, [a, c, b]);
    // Behind b every next word is certain: each is as sure as b, .1. So 1.3 in 80 against 1 + .3 + 6 x .1 = 1.9 in 100: they go along.
    let (round, _) = constrained(&["abqzqzqzqzqzqzqzq", "acqzqzqzqzqzqzqzq"], [0.5, 0.3, 0.1], vec![Time(0)]);
    assert_eq!((&round.words[..3], round.rows), (&[a, c, b][..], Rows(8)));
    assert_eq!(round.parents, [0, 0, 2, 3, 4, 5, 6]);
}

#[test]
fn putting_a_writer_back_preserves_output_counts_and_the_form_cursor() {
    let tok = text::Tokenizer::from_bytes(include_bytes!("../../text/tests/data/muse.json")).unwrap();
    // The form knows only this one answer, and no two of its letters are one word: each next word is certain, and it tells how many came before.
    let spelling = "qzjx".repeat(16);
    let answer = tok.encode(&spelling);
    assert_eq!(answer.len(), 64);
    let form = talk::Form::start(&grammar::Words::new(&tok), &[grammar::Grammar::one_of(&[&spelling]).unwrap()]);
    // Five pages of 16 rows, two prompts of 16: each chat fills its second page, and the first one takes the fifth. The second must go when its next word
    // is row 32: behind the word that came from the prompt and sixteen more. That certain words could stand ahead of it sends nobody away.
    const WRITTEN: usize = 17;
    let plan = Batching {
        company: vec![],
        common: 5,
        window: Window::Paged { pages: 12, rows: Rows(2048) },
        drafts: vec![Rows(0); 2],
        read: vec![Pass::new(64, 100)],
        write: vec![Pass::new(64, 100)],
        mixed: false,
        max_wait: Time(1000),
    };
    let mut desk = Desk::new(plan, Settings { slots: 2, longest: Pos(8192), company_us: 0 }.with_ahead(Rows(0)));
    let mut totals = [0; 2];
    for first in [200, 300] {
        let question = Question {
            prompt: (first..first + 16).map(Word).collect(),
            most: Rows(64),
            ends: [].into(),
            draw: Draw::Greedy,
            more: talk::More::new([0.5, 1., 1.2], vec![], tok.vocab_size() as u32, Some(form.clone()), None).unwrap(),
        };
        desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    }
    let mut returns = vec![];
    while let Some(order) = desk.next(Time(0)) {
        if let Order::Read { chunks, .. } = &order {
            for chunk in chunks {
                let Chunk::Read(prompt) = chunk else { unreachable!() };
                let emitted = totals[prompt.chat.0 as usize - 1];
                if emitted > 0 && prompt.last.is_some() {
                    let row = prompt.scores.as_ref().unwrap();
                    for (k, letter) in answer[..4].iter().enumerate() {
                        let change = row.changes.iter().find(|c| c.word == *letter).unwrap();
                        assert_eq!((change.count as usize, change.prompt), ((emitted - k).div_ceil(4), false), "read again as a prompt, counted as an answer");
                    }
                    let mask = row.allowed.as_ref().unwrap();
                    let allowed: Vec<_> = (0..tok.vocab_size() as u32).filter(|w| mask[*w as usize / 64] & (1 << (w % 64)) != 0).map(Word).collect();
                    assert_eq!(allowed, [answer[emitted]]);
                    returns.push(emitted);
                }
            }
        }
        let said = order.answers().iter().map(|chat| Said { words: vec![answer[totals[chat.0 as usize - 1]]], logs: None, drafts: Drafts::default() }).collect();
        for got in desk.done(order.piece(), said) {
            totals[got.chat.0 as usize - 1] += 1;
        }
    }
    assert_eq!(returns.first(), Some(&WRITTEN));
    assert!(desk.is_idle());
    assert_eq!(totals, [64, 64]);
}

#[test]
fn stop_word_cuts_logs_and_the_reusable_prefix_on_the_selected_branch() {
    let plan = Batching {
        company: vec![],
        common: 8,
        window: Window::Paged { pages: 8, rows: Rows(2048) },
        drafts: vec![Rows(7); 2],
        read: vec![Pass::new(64, 100)],
        write: vec![Pass::new(64, 100)],
        mixed: false,
        max_wait: Time(1000),
    };
    let mut desk = Desk::new(plan, Settings { slots: 2, longest: Pos(64), company_us: 0 });
    let question = |first, draw| Question {
        prompt: (first..first + 14).map(Word).collect(),
        most: Rows(8),
        ends: [Word(26)].into(),
        draw,
        more: talk::More::new([1., 0.25, 2.], vec![], 202048, None, Some(0)).unwrap(),
    };
    for (first, draw) in [(100, Draw::Greedy), (500, Draw::new(1., 0.95, 64, 0., 7).unwrap())] {
        desk.arrive(Ask { question: question(first, draw), alone: false, every_row: false }, Time(0)).unwrap();
    }
    let say = |ids: &[u32], drafts| {
        let words: Vec<_> = ids.iter().copied().map(Word).collect();
        let logs = words.iter().enumerate().map(|(i, &w)| Logs { drawn: Log::new(w, -((i + 1) as f32)).unwrap(), top: vec![] }).collect();
        Said { words, logs: Some(logs), drafts }
    };
    let read = desk.next(Time(0)).unwrap();
    let tree = Drafts { chances: vec![], words: [9, 10, 26].map(Word).to_vec(), parents: vec![0, 0, 2] };
    desk.done(read.piece(), vec![say(&[10], tree); 2]);
    let Order::Write { rounds, piece } = desk.next(Time(0)).unwrap() else { panic!("expected two writers") };
    assert_eq!(rounds.len(), 2);
    for r in &rounds {
        let last = &r.scores[3];
        assert_eq!(last.changes.iter().filter(|c| c.count > 0).map(|c| (c.word.0, c.count)).collect::<Vec<_>>(), [(10, 2), (26, 1)]);
    }
    let got = desk.done(piece, vec![say(&[10, 26, 42], Drafts::default()); 2]);
    assert_eq!(got.len(), 2);
    for g in got {
        assert_eq!(g.finish, Some(Finish::EndWord(Word(26))));
        assert_eq!(g.words, [Word(10), Word(26)]);
        assert_eq!(g.logs.unwrap().iter().map(|l| l.drawn.value()).collect::<Vec<_>>(), [-1., -2.]);
    }
    let mut next = question(100, Draw::Greedy);
    next.prompt = (100..114).chain([10, 10, 26, 42, 1]).map(Word).collect();
    desk.arrive(Ask { question: next, alone: false, every_row: false }, Time(0)).unwrap();
    let Order::Read { chunks, .. } = desk.next(Time(0)).unwrap() else { panic!("expected resumed prompt") };
    let Chunk::Read(p) = &chunks[0] else { unreachable!() };
    assert_eq!(p.from, Pos(16));
}
