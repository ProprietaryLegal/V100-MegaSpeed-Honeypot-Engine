// SPDX-License-Identifier: Apache-2.0
//! Execute the address and branch decisions of follow, shift, remember and look.
use super::*;
use doors::{Launch, draft::Remember};
use model::Step;

pub(super) struct Assistant {
    pub pages: [Vec<Option<Word>>; 5],
    shifted: usize,
    refused: usize,
}

pub(super) struct Round<'a> {
    pub mail: Mail<'a>,
    pub steps: &'a [Step],
    pub tables: &'a BTreeMap<u64, i32>,
    pub text: &'a BTreeMap<ChatNo, Vec<Word>>,
    pub chunks: &'a [Chunk],
    pub memory: &'a muse::Memory,
}

pub(super) fn layers(steps: &[Step]) -> impl Iterator<Item = &Remember> {
    steps.iter().filter_map(|s| match s {
        Step::Run(Launch::DraftRemember(d)) => Some(d),
        _ => None,
    })
}

impl Assistant {
    pub fn follow(&mut self, round: Round, pools: &mut [Vec<Option<Word>>; 2], answer: &mut Vec<u8>, propose: &impl Fn(Word) -> Drafts) {
        let Round { mail, steps, tables, text, chunks, memory: m } = round;
        let draws: Vec<_> = model::numbers(answer).collect();
        let rows: usize = chunks
            .iter()
            .map(|c| match c {
                Chunk::Read(p) => p.rows.0 as usize,
                Chunk::Write(r) => r.words.len(),
            })
            .sum();
        let asking: Vec<_> = chunks.iter().filter(|c| !matches!(c, Chunk::Read(p) if p.last.is_none())).map(Chunk::chat).collect();
        let sheet = if chunks.len() == 1 && rows <= 8 { &m.note } else { &m.sheet };
        let mut path: Vec<_> = (0..rows).map(Some).collect();
        let mut anchors = draws.clone();
        let mut extra = vec![0; asking.len()];
        let mut walk = None;
        let mut shifts = 0;
        let mut saved = vec![];
        let mut looks = 0;
        let mut turned = None;
        for step in steps {
            match step {
                Step::Run(Launch::DraftFollow(d)) => {
                    walk = Some(d);
                    assert_eq!((d.rows as usize, d.chats as usize, d.picks as usize, d.best), (rows, asking.len(), draws.len(), m.best));
                    for chat in 0..asking.len() {
                        let read = |i: usize| mail.get(d.requests, 5 * chat + i) as usize;
                        let (first, n, pick) = (read(0), read(1), read(2));
                        let mask = |i| mail.get(d.family, first + i) & 255;
                        let mut last = 0;
                        for i in 1..n {
                            if mask(i) == mask(last) | (1 << i) && mail.get(d.word, first + i) == draws[pick + last] {
                                last = i;
                                extra[chat] += 1;
                                path[first + extra[chat]] = Some(first + i);
                                self.shifted += usize::from(extra[chat] != i);
                            }
                        }
                        if n > 1 {
                            path[first + extra[chat] + 1..first + n].fill(None);
                            self.refused += usize::from(last == 0);
                        }
                        anchors[chat] = draws[pick + last];
                    }
                }
                Step::Run(Launch::DraftShift(d)) => {
                    let w = walk.unwrap();
                    let (pool, source, places) = [(&m.common, w.from_common, w.common), (&m.window, w.from_window, w.window)][shifts];
                    assert_eq!((d.source, d.to, d.slots, d.layers as usize), (source, places, pool.slots(), pool.keys.len()));
                    for (i, plane) in pool.keys.iter().chain(&pool.values).enumerate() {
                        let bytes = d.slots as u64 * 512;
                        assert_eq!(*plane, d.pool.part(i as u64 * bytes, bytes));
                    }
                    let bank = &mut pools[shifts];
                    let before = bank.clone();
                    for (row, &from) in path.iter().enumerate() {
                        if let Some(src) = from
                            && src != row
                        {
                            bank[mail.get(d.to, row) as usize] = before[mail.get(places, src) as usize];
                        }
                    }
                    shifts += 1;
                }
                Step::Run(Launch::DraftRemember(d)) => {
                    assert_eq!(d.path, walk.map(|w| w.path));
                    assert_eq!((d.places, d.angles), (sheet.window, sheet.angles));
                    let bank = &mut self.pages[saved.len()];
                    assert_eq!(bank.len(), d.slots as usize);
                    assert_eq!(d.rows as usize, rows);
                    for (row, &source) in path.iter().enumerate() {
                        let to = mail.get(d.places, row);
                        if let Some(src) = source
                            && to >= 0
                        {
                            bank[to as usize] = Some(Word(mail.get(sheet.word, src) as u32));
                        }
                    }
                    saved.push((d.keys, d.values));
                }
                Step::Run(Launch::DraftTurn(d)) => {
                    assert_eq!(d.extra, walk.map(|w| w.extra));
                    assert!(turned.replace((d.q, d.k, d.angles)).is_none());
                }
                Step::Run(Launch::DraftLook(d)) => {
                    let (q, k, angles) = turned.take().expect("queries and keys are turned before they meet");
                    assert_eq!((d.q, d.k), (q, k));
                    assert_eq!((d.keys, d.values), saved[looks]);
                    assert_eq!(d.extra, walk.map(|w| w.extra));
                    for (i, chat) in asking.iter().enumerate() {
                        let line = mail.get(d.requests, 5 * i + 4) as usize;
                        let end = mail.get(d.requests, 5 * i + 3) as usize + extra[i];
                        let mut expected = text[chat].clone();
                        let mut next = expected.last().unwrap().0 + 1;
                        for _ in 0..extra[i] {
                            expected.push(Word(next));
                            next += 1;
                        }
                        assert_eq!((end, anchors[i]), (expected.len(), next as i32));
                        for k in 0..d.block as usize {
                            let angle = i * (d.block as usize + 7) + extra[i] + k;
                            assert_eq!(mail.get(angles, 128 * angle) as u32, (((end + k) as f64).cos() as f32).to_bits());
                        }
                        // The first query sees the longest suffix. All later queries lose a row at the left.
                        for (pos, &word) in expected.iter().enumerate().skip(end.saturating_sub(2047)) {
                            let at = d.table.at + 4 * (line * d.pages as usize + pos / 16) as u64;
                            let physical = tables[&at] as usize * 16 + pos % 16;
                            assert_eq!(self.pages[looks][physical], Some(word), "draft layer {looks}, {chat:?}, position {pos}");
                        }
                    }
                    looks += 1;
                }
                Step::Run(Launch::DraftPropose(d)) => {
                    assert_eq!(looks, 5);
                    assert_eq!(d.anchor, walk.map_or(m.best, |w| w.anchor));
                    answer.resize((d.answer.at - m.best.at) as usize, 0xff);
                    for &anchor in &anchors[..d.chats as usize] {
                        let n = d.steps as usize;
                        let draft = propose(Word(anchor as u32));
                        let parents = (0..n).map(|i| if d.tree && !draft.parents.is_empty() { i32::from(draft.parents[i]) } else { i as i32 });
                        let words = draft.words[..n].iter().map(|w| w.0 as i32);
                        let chances = (0..n).map(|i| (1. / (1 + i) as f32).to_bits() as i32);
                        answer.extend([d.steps, anchor].into_iter().chain(words).chain(parents).chain(chances).flat_map(i32::to_le_bytes));
                    }
                }
                _ => (),
            }
        }
        assert_eq!(saved.len(), 5);
        let wide = matches!(chunks, [Chunk::Write(r)] if r.rows.0 > 8);
        if wide {
            assert_eq!(looks, 0);
        }
        assert_eq!(shifts, if draws.len() > asking.len() && !wide { 2 } else { 0 });
    }
}

fn packed(slots: u8, common: u32, window: u32, longest: u32) -> (Desk<Batching>, Card) {
    let width = if slots == 1 { 15 } else { 7 };
    let (desk, mut card) = sized(slots, common, window, 64, width, false, Pos(longest));
    let pack = pack::Pack::open(concat!(env!("PACKS"), "/tp1/rank0.hpk")).unwrap();
    let model = Muse::read(&[pack.head()]).unwrap();
    card.part = model.share(Counts { common, window }, Need { longest: Pos(longest), chats: slots, pass: 64 }).unwrap();
    card.room.resize(card.part.plan().letter as usize, 0);
    card.shapes = card.part.recorded().into_iter().map(|s| (s.clone(), card.part.steps(&s))).collect();
    card.draft = Some(Assistant { pages: std::array::from_fn(|_| vec![None; window as usize * 16]), shifted: 0, refused: 0 });
    (desk, card)
}

fn second(word: Word) -> Drafts {
    Drafts { chances: vec![], words: [Word(2)].into_iter().chain((1..=6).map(|n| Word(word.0 + n))).collect(), parents: vec![0, 0, 2, 3, 4, 5, 6] }
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn a_copy_can_miss_in_the_second_group_then_return_to_the_drafter() {
    let (mut desk, mut card) = packed(1, 12, 12, 160);
    let mut prompt: Vec<_> = (1000..1064).chain(1000..1006).map(Word).collect();
    // The first seven copied words all fit. The second copy goes wide,
    // then fails at 1024. Its tail must not be visible on return.
    prompt[24] = Word(26);
    card.ask(&mut desk, prompt, 50);
    card.run(&mut desk, second, None);
    assert!(card.shapes.keys().any(|s| s.rows() == 16 && s.asking().len() == 16 && s.drafts() == muse::Proposal::None));
    assert_eq!(card.text[&ChatNo(1)][70..], (1006..1056).map(Word).collect::<Vec<_>>());
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn shifted_rows_cross_the_window_then_feed_a_fork() {
    let (mut desk, mut card) = packed(1, 140, 132, 2096);
    for last in [10000, 10001] {
        card.ask(&mut desk, (1..2046).chain([last]).map(Word).collect(), 51);
        card.run(&mut desk, second, None);
        assert_eq!(card.text.last_key_value().unwrap().1.len(), 2096);
    }
    assert!(card.forks >= 2 && card.draft.unwrap().shifted > 0);
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn refused_trees_and_a_displaced_writer() {
    let (mut desk, mut card) = packed(2, 5, 12, 80);
    for first in [100, 500] {
        card.ask(&mut desk, (first..first + 16).map(Word).collect(), 64);
    }
    // Behind every fifth word no guess is right; elsewhere the second one is, beside the first.
    let some = |word: Word| if word.0 % 5 == 0 { Drafts { words: (2..9).map(Word).collect(), ..Drafts::default() } } else { second(word) };
    card.run(&mut desk, some, None);
    // Changing proposal widths can put the same writer back several times.
    assert!(card.starts[&ChatNo(2)] > 1);
    assert!(card.text.values().all(|words| words.len() == 80));
    let assistant = card.draft.unwrap();
    assert!(assistant.shifted > 0 && assistant.refused > 0);
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn both_movers_keep_every_path_through_seven_rows() {
    for with_card in [false, true] {
        let (mut desk, mut card) = if with_card { packed(1, 6, 6, 64) } else { setup(1, 6, 6, 64, 7, false) };
        for bits in 0..128 {
            let first = 1000 * (bits + 1);
            card.ask(&mut desk, (first..first + 14).map(Word).collect(), 10);
            card.run(
                &mut desk,
                |root| {
                    let mut tree = Drafts::default();
                    let (mut parent, mut next) = (0, root.0 + 1);
                    for i in 0..7 {
                        tree.parents.push(parent);
                        if bits & (1 << i) != 0 {
                            tree.words.push(Word(next));
                            next += 1;
                            parent = i + 1;
                        } else {
                            tree.words.push(Word(10 + u32::from(i)));
                        }
                    }
                    tree
                },
                None,
            );
            assert_eq!(card.text.last_key_value().unwrap().1.len(), 24);
        }
    }
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
#[should_panic(expected = "draft layer 4")]
fn a_stale_fifth_layer_is_seen() {
    let (mut desk, mut card) = packed(1, 4, 4, 64);
    card.ask(&mut desk, (100..117).map(Word).collect(), 1);
    card.run(&mut desk, second, None);
    card.draft.as_mut().unwrap().pages[4].fill(None);
    card.ask(&mut desk, (100..119).map(Word).collect(), 1);
    card.run(&mut desk, second, None);
}
