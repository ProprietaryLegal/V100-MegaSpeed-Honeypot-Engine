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
