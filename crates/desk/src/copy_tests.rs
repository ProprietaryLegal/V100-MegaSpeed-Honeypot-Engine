// SPDX-License-Identifier: Apache-2.0
use super::*;

fn block(first: u32, n: u32) -> Vec<Word> {
    (first..first + n).map(Word).collect()
}

fn lookup(prompt: &[Word], answer: &[Word], window: usize) -> Option<usize> {
    let text = Text(prompt, answer);
    let mut index = Copies::new(prompt.len(), text.len(), window);
    index.learn(text);
    index.propose(text, Rows(8), true).map(|p| p.from)
}

#[test]
fn require_the_entire_continuation_and_prefer_length_then_recency() {
    let mut prompt = block(0, 30);
    let answer = block(0, 12);
    prompt.extend(block(6, 13));
    assert_eq!(lookup(&prompt, &answer, 32), Some(12));
    prompt.extend(block(0, 19));
    assert_eq!(lookup(&prompt, &answer, 32), Some(55));
    prompt.pop();
    // Twelve matching words allow the last source word to be the
    // first already confirmed answer word. Eleven do not.
    assert_eq!(lookup(&prompt, &answer, 32), Some(55));
    let answer = block(0, 11);
    prompt.pop();
    assert_eq!(lookup(&prompt, &answer, 32), Some(11));
    assert_eq!(lookup(&block(0, 12), &block(0, 6), 32), None);
    assert_eq!(lookup(&block(0, 13), &block(0, 6), 32), Some(6));
    assert_eq!(lookup(&block(0, 13), &block(0, 5), 32), None);
}

#[test]
fn cross_a_crowded_window_and_apply_the_two_distances() {
    let mut prompt = block(0, 80);
    for _ in 0..32 {
        prompt.extend(block(2, 13));
    }
    let mut answer = vec![Word(300)];
    answer.extend(block(0, 8));
    assert_eq!(lookup(&prompt, &answer, 450), Some(8));
    assert_eq!(lookup(&prompt, &answer, 2048), None);
    // With all 32 distractors in the same window, only eight are searched.
    assert_eq!(lookup(&prompt, &answer[1..], 2048), None);
    assert_eq!(lookup(&prompt[..80], &answer[1..], 2048), Some(8));
    let mut later = vec![Word(300)];
    later.extend(block(0, 69));
    assert_eq!(lookup(&prompt, &later, 2048), None);
    later.push(Word(69));
    assert_eq!(lookup(&prompt, &later, 2048), Some(70));
}

#[test]
fn generated_sources_require_twelve_and_declined_copies_wait_for_evidence() {
    let mut answer = block(0, 32);
    answer.extend(block(0, 11));
    assert_eq!(lookup(&[], &answer, 8), None);
    answer.push(Word(11));
    assert_eq!(lookup(&[], &answer, 8), Some(12));
    let mut index = Copies::new(0, 100, 8);
    index.learn(Text(&[], &answer));
    let p = index.propose(Text(&[], &answer), Rows(8), true).unwrap();
    index.issue(None, Some(p), Rows(8));
    index.observe(5);
    answer.extend(block(12, 6));
    index.learn(Text(&[], &answer));
    assert_eq!(index.copied.totals(), (0, 0));
    answer.push(Word(18));
    index.learn(Text(&[], &answer));
    assert_eq!(index.copied.totals(), (7, 7));
}

#[test]
fn a_good_card_displaces_bad_copies_and_wide_requires_evidence() {
    let prompt = block(0, 100);
    let answer = block(0, 10);
    let text = Text(&prompt, &answer);
    let mut c = Copies::new(100, 240, 2048);
    c.learn(text);
    let small = c.propose(text, Rows(16), true).unwrap();
    assert_eq!(small.rows(), Rows(8));
    c.issue(Some(small), None, Rows(8));
    c.observe(7);
    assert_eq!(c.propose(text, Rows(16), true).unwrap().rows(), Rows(16));
    assert_eq!(c.propose(text, Rows(16), false).unwrap().rows(), Rows(8));
    c.issue(None, None, Rows(8));
    c.observe(7);
    for _ in 0..8 {
        c.issue(Some(small), None, Rows(8));
        c.observe(0);
    }
    assert!(!c.pays(small, 7, true));
    assert!(c.propose(text, Rows(8), true).is_none());
    assert_eq!(c.copied.totals(), (56, 0));
}

#[test]
fn a_long_matched_copy_blends_length_with_history() {
    let prompt = block(0, 200);
    // 1. Clean history (no misses): a long 32-word verbatim match widens immediately to 16 rows.
    let mut clean = Copies::new(200, 400, 32);
    let mut ans_clean = vec![Word(900); 10];
    ans_clean.extend(block(20, 32));
    let text_clean = Text(&prompt, &ans_clean);
    clean.learn(text_clean);
    let wide_pick = clean.propose(text_clean, Rows(16), true).expect("32-word clean match");
    assert_eq!(wide_pick.rows(), Rows(16));
    assert!(clean.chances(wide_pick)[0].parts() > Chance::of(0.94).unwrap().parts());

    // 2. Poisoned history (eight consecutive misses): both history and 1 - 1.2/n have a say —
    // length lifts chances above pure history (0.45) for recovery, without erasing misses or jumping to 16 rows.
    let mut c = Copies::new(200, 400, 32);
    let short_ans = block(0, 10);
    let short_text = Text(&prompt, &short_ans);
    c.learn(short_text);
    let small = c.propose(short_text, Rows(16), true).unwrap();
    for _ in 0..8 {
        c.issue(Some(small), None, Rows(8));
        c.observe(0);
    }
    assert_eq!(c.copied.totals(), (56, 0));
    let mut answer = vec![Word(900); 30];
    answer.extend(block(20, 24));
    let text = Text(&prompt, &answer);
    c.learn(text);
    let pick = c.propose(text, Rows(16), true).expect("24-word verbatim match must be proposed");
    assert_eq!(pick.rows(), Rows(8), "prior misses must block immediate 16-row widening");
    let ch = c.chances(pick)[0].parts();
    assert!(
        ch > Chance::of(0.55).unwrap().parts() && ch < Chance::of(0.75).unwrap().parts(),
        "expected blended chance between history (0.45) and 1-1.2/24 (0.95), got {:?}",
        c.chances(pick)[0]
    );
}

#[test]
#[ignore = "reads 260,000 Muse word IDs from copy-replay.py --time on stdin"]
fn index_cost() {
    use std::hint::black_box;
    use std::io::Read;
    use std::time::Instant;
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let words: Vec<_> = input.split_whitespace().map(|s| Word(s.parse().unwrap())).collect();
    assert_eq!(words.len(), 260000);
    let (prompt, answer) = words.split_at(240000);
    let mut index = Copies::new(prompt.len(), words.len(), 2048);
    let start = Instant::now();
    index.learn(Text(prompt, &[]));
    let build = start.elapsed();
    let start = Instant::now();
    for n in 1..=answer.len() {
        let text = Text(prompt, &answer[..n]);
        index.learn(text);
        let p = index.propose(text, Rows(16), true);
        if let Some(pick) = p {
            black_box(pick.drafts(text));
        }
        black_box(p);
    }
    let ns = start.elapsed().as_nanos() / answer.len() as u128;
    let bytes = std::mem::size_of::<Copies>() + index.heads.capacity() * 8 + index.older.capacity() * 4;
    println!("260000 words, {bytes} index bytes, 240000 prompt words in {build:?}, 20000 additions and lookups at {ns} ns/round");
    assert!(bytes <= 6 * words.len());
}

/// A chat of 300 words that repeat after 150 reads and writes, with and without `tidy` while the cards work: what every order checks.
fn orders(tidies: bool) -> Vec<Vec<Word>> {
    use crate::*;
    let plan = Batching {
        common: 64, window: Window::None, drafts: vec![Rows(7)], read: vec![Pass::new(256, 10)], write: vec![Pass::new(16, 1)], max_wait: Time(100), mixed: false, company: vec![],
    };
    let mut desk = Desk::new(plan, Settings { slots: 1, longest: Pos(1000), company_us: 0 });
    let prompt: Vec<Word> = block(1, 150).into_iter().chain(block(1, 150)).collect();
    desk.arrive(Ask { question: Question { prompt: prompt.into(), most: Rows(60), ends: [].into(), draw: Draw::Greedy, more: None }, alone: false, every_row: false }, Time(0)).unwrap();
    let (mut checked, mut next) = (vec![], 1);
    while let Some(order) = desk.next(Time(0)) {
        if tidies { desk.tidy() }
        let learned = desk.books.as_ref().unwrap().copies[&ChatNo(1)].older.len() + KEY - 1;
        let round = match &order {
            // 256 words, then 44, and with these the first word is drawn. A prompt that goes on is learned when its rows are through.
            Order::Read { chunks, .. } => { assert_eq!(learned, match chunks[0] { Chunk::Read(Prompt { last: None, .. }) => KEY - 1, _ if tidies => 300, _ => 256 }); vec![] }
            Order::Write { rounds, .. } => rounds[0].words.to_vec(),
            other => panic!("{other:?}"),
        };
        // The answer says the first words once more.
        let right = round.iter().skip(1).zip(next..).take_while(|(word, at)| word.0 == *at).count() as u32;
        let words = if order.answers().is_empty() { vec![] } else { block(next, right + 1) };
        next += words.len() as u32;
        checked.push(round);
        let said = if words.is_empty() { vec![] } else { vec![Said { words, logs: None, drafts: Drafts { words: block(900, 7), parents: vec![], chances: vec![] } }] };
        desk.done(order.piece(), said);
    }
    checked
}

#[test]
fn a_long_prompt_is_learned_while_the_cards_read_its_end() {
    let orders = [false, true].map(orders);
    assert_eq!(orders[0], orders[1]);
    // Copies were found: the last order checks no word that the card guessed.
    assert!(orders[1].last().unwrap()[1..].iter().all(|word| word.0 < 900) && orders[1].len() < 20, "{:?}", orders[1]);
}

/// A matching eight-word + five-guess source lying behind 200 false matches (both 6-word
/// false matches and 8-word false matches with different guesses) must still be found.
#[test]
fn repeat_finds_source_behind_200_false_matches() {
    let prefix = [Word(10), Word(11), Word(12), Word(13), Word(14), Word(15), Word(16), Word(17)];
    let guesses = [Word(50), Word(51), Word(52), Word(53), Word(54)];
    for false_eight in [false, true] {
        let mut prompt = Vec::new();
        prompt.extend_from_slice(&prefix);
        let source_end = prompt.len();
        prompt.extend_from_slice(&guesses);
        // 200 closer distractors that share the 6-word KEY (or all 8 words) but fail the full check.
        for k in 0..200u32 {
            if false_eight {
                prompt.extend_from_slice(&prefix);
                prompt.extend_from_slice(&[Word(600 + k), Word(601), Word(602), Word(603), Word(604)]);
            } else {
                prompt.extend_from_slice(&[Word(700 + k), Word(701 + k)]);
                prompt.extend_from_slice(&prefix[2..]);
                prompt.extend_from_slice(&guesses);
            }
        }
        let answer = prefix.to_vec();
        let text = Text(&prompt, &answer);
        let mut index = Copies::new(prompt.len(), text.len(), 127);
        index.learn(text);
        let found = index.repeat(text, &guesses).expect("source behind 200 false matches must be found");
        assert_eq!(found.0.get(), text.len() - source_end, "false_eight={false_eight}");
        assert_eq!(found.six(text, 0)[..5], guesses);
    }
}

/// `Copies::repeat` must stay bounded under 50 us per round even on a 500,000-word repetitive
/// prompt with non-matching drafter guesses.
#[test]
fn finding_8_copies_repeat_unbounded_walk_stalls_every_round() {
    use std::time::{Duration, Instant};

    let measure = |prompt_len: usize| -> Duration {
        let prompt: Vec<Word> = (0..prompt_len).map(|i| Word(100 + (i as u32 % 6))).collect();
        let mut answer: Vec<Word> = (0..8).map(|i| Word(100 + (i as u32 % 6))).collect();
        let mut index = Copies::new(prompt.len(), prompt.len() + 64, 127);
        index.learn(Text(&prompt, &answer));
        let non_matching = [Word(102), Word(103), Word(104), Word(105), Word(999)];
        let rounds = 40u32;
        let mut total = Duration::ZERO;
        for _ in 0..rounds {
            let t0 = Instant::now();
            let found = index.repeat(Text(&prompt, &answer), &non_matching);
            total += t0.elapsed();
            assert!(found.is_none());
            answer.push(Word(100 + (answer.len() as u32 % 6)));
            index.learn(Text(&prompt, &answer));
        }
        total / rounds
    };
    let small = measure(5_000);
    let large = measure(500_000);
    assert!(
        large < Duration::from_micros(50),
        "Copies::repeat on 500,000 repetitive words took {large:?}/round (limit 50 us; 5,000 words: {small:?}/round)",
    );
}
