// SPDX-License-Identifier: Apache-2.0
//! Follow the bytes the host sends. Only pages and tables survive between letters.
use super::{Counts, head};
use desk::{Ask, Batching, Chunk, Desk, Drafts, Draw, Order, Pass, Question, Settings, Window};
use doors::Spot;
use model::{Family, Letter, Part};
use muse::{Muse, Need, Shape, Share};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use units::*;

#[path = "draft_replay.rs"]
mod draft_replay;

struct Card {
    part: Share,
    room: Vec<u8>,
    // Card addresses, in bytes. Unknown entries are never page zero by default.
    tables: BTreeMap<u64, i32>,
    pages: [Vec<Option<Word>>; 2],
    draft: Option<draft_replay::Assistant>,
    assigned: BTreeMap<(ChatNo, usize, usize), usize>,
    shapes: HashMap<Shape, Vec<model::Step>>,
    text: BTreeMap<ChatNo, Vec<Word>>,
    starts: BTreeMap<ChatNo, usize>,
    forks: usize,
    leaves: usize,
}

// The bytes written by this order alone, including merged transfers.
struct Mail<'a> {
    parts: &'a [(Spot, usize)],
    bytes: &'a [u8],
}

impl Mail<'_> {
    fn get(&self, field: Spot, i: usize) -> i32 {
        let at = field.part(i as u64 * 4, 4);
        let (part, from) = self.parts.iter().find(|(p, _)| p.at <= at.at && p.end() >= at.end()).expect("missing letter field");
        let start = from + (at.at - part.at) as usize;
        i32::from_le_bytes(self.bytes[start..start + 4].try_into().unwrap())
    }
}

fn setup(slots: u8, common: u32, window: u32, pass: u32, drafts: u32, mixed: bool) -> (Desk<Batching>, Card) {
    sized(slots, common, window, pass, drafts, mixed, Pos(8192))
}

fn sized(slots: u8, common: u32, window: u32, pass: u32, drafts: u32, mixed: bool, longest: Pos) -> (Desk<Batching>, Card) {
    let plan = Batching {
        company: vec![],
        common,
        window: Window::Paged { pages: window, rows: Rows(2048) },
        drafts: vec![Rows(drafts); slots.into()],
        read: vec![Pass::new(pass, 100)],
        write: vec![Pass::new(64, 100)],
        mixed,
        max_wait: Time(1000),
    };
    let settings = Settings { slots, longest, company_us: 0 }.with_ahead(Rows(0));
    let part = Muse::read(&[&head()]).unwrap().share(Counts { common, window }, Need { longest, chats: slots, pass }).unwrap();
    let room = vec![0; part.plan().letter as usize];
    let [(spot, data)] = &part.plan().fixed[..] else { panic!("missing positions") };
    assert_eq!(*spot, part.memory().counting);
    assert!(model::numbers(data).eq(0..pass.max(64) as i32));
    let shapes = part.recorded().into_iter().map(|s| (s.clone(), part.steps(&s))).collect();
    let pages = [common, window].map(|n| vec![None; 16 * n as usize]);
    (
        Desk::new(plan, settings),
        Card {
            part,
            room,
            tables: BTreeMap::new(),
            pages,
            draft: None,
            shapes,
            assigned: BTreeMap::new(),
            text: BTreeMap::new(),
            starts: BTreeMap::new(),
            forks: 0,
            leaves: 0,
        },
    )
}

impl Card {
    fn ask(&mut self, desk: &mut Desk<Batching>, prompt: Vec<Word>, most: u32) {
        let draw = Draw::new(0.8, 0.9, 32, 0.0, 0x1234_5678_9abc_def0).unwrap();
        let question = Question { more: None, prompt: prompt.clone().into(), most: Rows(most), ends: [].into(), draw };
        let chat = desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        self.text.insert(chat, prompt);
    }

    fn run(&mut self, desk: &mut Desk<Batching>, propose: impl Fn(Word) -> Drafts, leave_every: Option<u64>) {
        let mut audited = HashSet::new();
        while let Some(order) = desk.next(Time(0)) {
            let piece = order.piece();
            let mut letter = Letter::new(&mut self.room);
            let shape = self.part.letter(&order, &mut letter);
            let (parts, copies) = (letter.parts().to_vec(), letter.copies().to_vec());
            let m = self.part.memory();
            let mail = Mail { parts: &parts, bytes: &self.room };
            let alone = matches!(shape, Shape::Alone { .. });
            let sheet = if alone { &m.note } else { &m.sheet };
            let steps = self.part.steps(&shape);
            if let Some(previous) = self.shapes.get(&shape) {
                assert!(steps == *previous, "steps changed with the same shape {shape:?}");
            }
            if audited.insert(shape.clone()) {
                check_doors(m, &shape, &steps);
                let mut known = vec![m.plan.weights, m.counting];
                known.extend(m.plan.kept.iter().copied().filter(|p| *p != m.note.all && *p != m.sheet.all));
                known.extend(parts.iter().map(|p| p.0));
                model::audit(&steps, &known).unwrap();
                let no_words: Vec<_> = known.into_iter().filter(|p| !p.meets(sheet.word)).collect();
                assert!(model::audit(&steps, &no_words).unwrap_err().contains("word"));
            }
            let steps = self.shapes.entry(shape.clone()).or_insert(steps);
            for tables in [&m.common_tables, &m.window_tables] {
                for &(part, from) in &parts {
                    if !part.meets(tables.all) {
                        continue;
                    }
                    for at in (part.at.max(tables.all.at)..part.end().min(tables.all.end())).step_by(4) {
                        let start = from + (at - part.at) as usize;
                        self.tables.insert(at, i32::from_le_bytes(self.room[start..start + 4].try_into().unwrap()));
                    }
                }
            }
            // K and V are each two heads of 128 halves. Every layer must get the same moves.
            let mut accounted = 0;
            for (bank, pool) in [&m.common, &m.window].iter().enumerate() {
                let moves = |base: &Spot, width| {
                    copies
                        .iter()
                        .filter(|(to, _)| base.meets(*to))
                        .map(|(to, from)| {
                            assert!(to.end() <= base.end() && from.end() <= base.end());
                            assert_eq!((to.bytes, to.bytes % width, (to.at - base.at) % width, (from.at - base.at) % width), (from.bytes, 0, 0, 0));
                            (((to.at - base.at) / width) as usize, ((from.at - base.at) / width) as usize, (to.bytes / width) as usize)
                        })
                        .collect::<Vec<_>>()
                };
                let first = moves(&pool.keys[0], 512);
                for base in pool.keys.iter().chain(&pool.values) {
                    assert_eq!(moves(base, 512), first);
                    accounted += first.len();
                }
                if bank == 1 && let Some(draft) = &mut self.draft {
                    for (layer, remember) in draft_replay::layers(steps).enumerate() {
                        for base in [remember.keys, remember.values] {
                            assert_eq!(moves(&base, 2048), first);
                            accounted += first.len();
                        }
                        for &(to, from, n) in &first {
                            draft.pages[layer].copy_within(from..from + n, to);
                        }
                    }
                }
                for (to, from, n) in first {
                    self.pages[bank].copy_within(from..from + n, to);
                }
            }
            assert_eq!(accounted, copies.len());

            let chunks = match &order {
                Order::Read { chunks, .. } => chunks.clone(),
                Order::Write { rounds, .. } => rounds.iter().cloned().map(Chunk::Write).collect(),
                Order::Part { .. } | Order::Guess { .. } => unreachable!(),
            };
            let mut asking = vec![];
            let mut answer = vec![];
            let mut rows = vec![];
            let mut stores = BTreeSet::new();
            for chunk in &chunks {
                let chat = chunk.chat();
                let history = &self.text[&chat];
                let (from, slot, pages, words, parents) = match chunk {
                    Chunk::Read(p) => {
                        if p.start.is_some() {
                            self.assigned.retain(|&(owner, _, _), _| owner != chat);
                            *self.starts.entry(chat).or_default() += 1;
                        }
                        assert_eq!(&*p.words, history);
                        let at = p.from.0 as usize;
                        (at, p.slot, &p.pages, &history[at..at + p.rows.0 as usize], &[][..])
                    }
                    Chunk::Write(r) => {
                        assert_eq!(r.from.0 as usize + 1, history.len());
                        assert_eq!(Some(&r.words[0]), history.last());
                        (r.from.0 as usize, r.slot, &r.pages, &r.words[..], &r.parents[..])
                    }
                };
                self.forks += usize::from(pages.common.fork.is_some()) + usize::from(pages.window.fork.is_some());
                for (bank, change) in [&pages.common, &pages.window].iter().enumerate() {
                    for (i, page) in change.add.iter().enumerate() {
                        let id = (chat, bank, change.first.0 as usize / 16 + i);
                        assert!(self.assigned.insert(id, page.0 as usize).is_none());
                    }
                }
                for (k, &word) in words.iter().enumerate() {
                    let row = rows.len();
                    assert_eq!(mail.get(sheet.word, row), word.0 as i32);
                    let mut path = vec![k];
                    while *path.last().unwrap() > 0 {
                        let i = *path.last().unwrap() - 1;
                        path.push(if parents.is_empty() { i } else { parents[i] as usize });
                    }
                    path.reverse();
                    let pos = from + path.len() - 1;
                    for (i, angle) in [(0, (pos as f64).cos()), (64, (pos as f64).sin())] {
                        assert_eq!(mail.get(sheet.angles, row * 128 + i) as u32, (angle as f32).to_bits());
                    }
                    if matches!(chunk, Chunk::Write(_)) || matches!(chunk, Chunk::Read(p) if p.last.is_some() && k+1 == words.len()) {
                        let dice = asking.len() * 8;
                        assert_eq!(mail.get(sheet.dice, dice + 4) as u32, 0x9abc_def0);
                        assert_eq!(mail.get(sheet.dice, dice + 5), 0x1234_5678);
                        assert_eq!(mail.get(sheet.dice, dice + 6), pos as i32 + 1);
                        assert_eq!(mail.get(sheet.dice, dice + 7), 0);
                        asking.push(row as i32);
                        answer.extend((word.0 as i32 + 1).to_le_bytes());
                    }
                    for (bank, (field, change)) in [(sheet.common, &pages.common), (sheet.window, &pages.window)].into_iter().enumerate() {
                        let dest = mail.get(field, row);
                        if from + k < change.read_only.0 as usize {
                            assert_eq!(dest, -1);
                        } else {
                            let physical = self.assigned[&(chat, bank, (from + k) / 16)] * 16 + (from + k) % 16;
                            assert_eq!(dest as usize, physical);
                            assert!(stores.insert((bank, physical)), "two writes to the same row");
                            self.pages[bank][physical] = Some(word);
                        }
                    }
                    rows.push((chat, slot, from, words, path));
                }
            }
            assert_eq!(shape.asking(), asking);
            assert_eq!(shape.rows() as usize, rows.len());
            // All stores precede all reads. Follow each group mask and its absolute page line.
            let mut group = 0;
            for (row, (chat, slot, from, words, path)) in rows.iter().enumerate() {
                let (line, before, mask) = match &shape {
                    Shape::Relay { .. } => panic!("single team"),
                    Shape::Scored { .. } | Shape::Tower(_) | Shape::Pictures { .. } => panic!("no score settings or pictures in this case"),
                    Shape::Pass { chats, .. } => {
                        let mut start = 0;
                        let (i, look) = chats
                            .iter()
                            .enumerate()
                            .find(|(_, c)| {
                                start += c.rows as usize;
                                start > row
                            })
                            .unwrap();
                        let len = mail.get(sheet.length, i);
                        assert_eq!(len, look.length);
                        (look.line as usize, len as usize - (start - row) + 1, 0)
                    }
                    Shape::Alone { .. } | Shape::Groups { .. } => {
                        while mail.get(sheet.starts, group + 1) as usize <= row {
                            group += 1;
                        }
                        let size = mail.get(sheet.starts, group + 1) - mail.get(sheet.starts, group);
                        assert!((1..=8).contains(&size));
                        let line = if alone { m.common_tables.lines.len() - 1 } else { mail.get(sheet.whose, group) as usize };
                        let family = mail.get(sheet.family, row);
                        assert_eq!(family >> 8, (family & 255).count_ones() as i32 - 1);
                        (line, (mail.get(sheet.length, group) - size) as usize, family & 255)
                    }
                };
                if !alone {
                    assert_eq!(line, slot.0 as usize);
                }
                let pos = from + path.len() - 1;
                let visible = (0..before).chain((0..8).filter(|bit| mask & (1 << bit) != 0).map(|bit| before + bit));
                assert_eq!(visible.clone().count(), pos + 1);
                for (bank, table) in [&m.common_tables, &m.window_tables].iter().enumerate() {
                    let skip = if bank == 0 { 0 } else { (pos + 1).saturating_sub(2048) };
                    for (i, logical) in visible.clone().enumerate().skip(skip) {
                        let want = if i < *from { self.text[chat][i] } else { words[path[i - from]] };
                        let at = table.lines[line].spot.at + 4 * (logical / 16) as u64;
                        let page = usize::try_from(self.tables[&at]).unwrap();
                        assert_eq!(page, self.assigned[&(*chat, bank, logical / 16)]);
                        let physical = page * 16 + logical % 16;
                        assert_eq!(
                            self.pages[bank][physical],
                            Some(want),
                            "{piece:?} {chat:?} row {row} bank {bank} line {line} logical {logical} physical {physical}"
                        );
                    }
                }
            }
            if leave_every.is_some_and(|n| piece.0 % n == 0) {
                assert!(desk.leave(chunks.last().unwrap().chat()));
                self.leaves += 1;
            }
            if let Some(draft) = &mut self.draft {
                let round = draft_replay::Round { mail, steps, tables: &self.tables, text: &self.text, chunks: &chunks, memory: m };
                draft.follow(round, &mut self.pages, &mut answer, &propose);
            }
            let mut said = self.part.said(&order, &answer).unwrap();
            if self.draft.is_none() {
                for reply in &mut said {
                    reply.drafts = propose(*reply.words.last().unwrap());
                }
            }
            for got in desk.done(piece, said) {
                let text = self.text.get_mut(&got.chat).unwrap();
                for word in got.words {
                    assert_eq!(word.0, text.last().unwrap().0 + 1);
                    text.push(word);
                }
            }
        }
        assert!(desk.is_idle());
    }
}

fn chain(word: Word) -> Drafts {
    Drafts { chances: vec![], words: vec![Word(word.0 + 1), Word(2), Word(3)], parents: vec![] }
}

#[test]
fn put_back_and_return() {
    let (mut desk, mut card) = setup(2, 5, 12, 64, 0, false);
    for begin in [100, 500] {
        card.ask(&mut desk, (begin..begin + 16).map(Word).collect(), 64);
    }
    card.run(&mut desk, chain, None);
    assert_eq!(card.starts[&ChatNo(2)], 2);
}

#[test]
fn small_pools() {
    let mut seed = 1228_u32;
    let mut pick = |n| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) % n
    };
    for mixed in [true, false] {
        let (mut desk, mut card) = setup(4, 9, 14, 24, 3, mixed);
        for _ in 0..48 {
            for _ in 0..6 {
                let a = 1000 * (1 + pick(4));
                let b = a + 100 + pick(300);
                let n = pick(36);
                let words = (a..a + n).chain(b..b + 1 + pick(20)).map(Word).collect();
                card.ask(&mut desk, words, 1 + pick(80));
            }
            card.run(&mut desk, chain, Some(29));
        }
        assert!(card.starts.values().any(|&n| n > 1));
        assert!(card.forks > 0 && card.leaves > 0);
    }
}

#[test]
fn second_branch_crosses_a_page_and_becomes_history() {
    let (mut desk, mut card) = setup(2, 12, 12, 64, 7, true);
    for first in [100, 500] {
        card.ask(&mut desk, (first..first + 14).map(Word).collect(), 13);
    }
    // Two siblings, then a chain on the second. A group of eight per chat.
    card.run(
        &mut desk,
        |word| Drafts { chances: vec![], words: [Word(2)].into_iter().chain((1..=6).map(|n| Word(word.0 + n))).collect(), parents: vec![0, 0, 2, 3, 4, 5, 6] },
        None,
    );
}

#[test]
fn all_pass_cuts_and_a_full_group_of_writers() {
    for pass in [9, 64, 65, 512, 513, 4096] {
        let (mut desk, mut card) = setup(2, 280, 272, pass, 0, false);
        // The first prompt asks in the middle of a pass, the second still has a row to read.
        card.ask(&mut desk, (20..23).map(Word).collect(), 2);
        card.ask(&mut desk, (100..100 + pass - 2).map(Word).collect(), 3);
        card.run(&mut desk, chain, None);
        assert_eq!(card.text[&ChatNo(2)].last(), Some(&Word(100 + pass)));
    }
    let (mut desk, mut card) = setup(64, 64, 64, 64, 0, false);
    for i in 0..64 {
        card.ask(&mut desk, vec![Word(100 * i)], 3);
    }
    card.run(&mut desk, chain, None);
    assert_eq!(card.starts.len(), 64);
}

#[test]
fn window_pages_wrap_and_a_changed_suffix_forks() {
    let (mut desk, mut card) = setup(1, 160, 134, 64, 0, false);
    for last in [10000, 10001] {
        card.ask(&mut desk, (1..2360).chain([last]).map(Word).collect(), 3);
        card.run(&mut desk, chain, None);
    }
    assert!(card.forks >= 2);
}

#[test]
fn probe_between_two_turns_leaves_the_pages_alone() {
    let (mut desk, mut card) = setup(1, 4, 4, 8, 0, false);
    card.ask(&mut desk, (100..119).map(Word).collect(), 2);
    card.run(&mut desk, chain, None);
    let mut probe = Letter::new(&mut card.room);
    let shape = card.part.recorded().remove(0);
    card.part.blank(&shape, &mut probe);
    assert!(probe.copies().is_empty());
    let note = &card.part.memory().note;
    assert!(probe.parts().iter().all(|(s, _)| s.at >= note.all.at && s.end() <= note.all.end()));
    let parts = probe.parts().to_vec();
    let mail = Mail { parts: &parts, bytes: &card.room };
    for i in 0..shape.rows() as usize {
        assert_eq!((mail.get(note.common, i), mail.get(note.window, i)), (-1, -1));
    }
    card.ask(&mut desk, (100..122).map(Word).collect(), 2);
    card.run(&mut desk, chain, None);
    assert!(card.forks >= 2);
}

#[test]
#[should_panic(expected = "logical 0 physical")]
fn a_corrupt_saved_prefix_is_seen() {
    let (mut desk, mut card) = setup(1, 4, 4, 8, 0, false);
    card.ask(&mut desk, (100..116).map(Word).collect(), 1);
    card.run(&mut desk, chain, None);
    let page = card.assigned[&(ChatNo(1), 0, 0)];
    card.pages[0][16 * page] = Some(Word(101));
    card.ask(&mut desk, (100..117).map(Word).collect(), 1);
    card.run(&mut desk, chain, None);
}

// The five leaders of the recorded Muse answers, question 1, with their common
// offset removed. At p=.95 all five survive. Read the actual draw letter.
fn winner(mail: &Mail, dice: Spot, row: usize) -> u32 {
    let field = |i: usize| mail.get(dice, 8 * row + i) as u32;
    assert_eq!([field(0), field(1), field(2)], [1f32.to_bits(), 0.95f32.to_bits(), 0]);
    assert!(matches!(field(3), 64 | 0));
    let scores = [(919, 0.), (3815, -0.28125), (1154, -0.6328125), (563, -1.1015625), (64797, -1.9453125)];
    let race = |(word, score): (u32, f64)| {
        let [mut a, mut b, mut c, mut d] = [field(6), field(7), word, 0];
        let (mut x, mut y) = (field(4), field(5));
        // Philox4x32-10, keyed by the seed and indexed by position and global word.
        for _ in 0..10 {
            let l = u64::from(a) * 0xd2511f53;
            let r = u64::from(c) * 0xcd9e8d57;
            (a, b, c, d) = ((r >> 32) as u32 ^ b ^ x, r as u32, (l >> 32) as u32 ^ d ^ y, l as u32);
            x = x.wrapping_add(0x9e3779b9);
            y = y.wrapping_add(0xbb67ae85);
        }
        let u = (((u64::from(a) << 20) | u64::from(b >> 12)) as f64 + 0.5) / (1u64 << 52) as f64;
        score - (-u.ln()).ln()
    };
    scores.into_iter().max_by(|&a, &b| race(a).total_cmp(&race(b))).unwrap().0
}

#[test]
fn same_draw_after_prompt_cuts_company_trees_and_reuse() {
    // Independently drawn by kernels/draw/reference.py on the five recorded logits.
    let expected = [919, 1154, 3815, 3815, 1154, 919, 3815, 919];
    for (cut, company, drafts) in [(8, false, 0), (64, true, 2), (512, false, 2)] {
        let (mut desk, mut card) = setup(2, 24, 24, cut, drafts, false);
        for repeat in [false, true] {
            let mut ask = |first, k, seed| {
                let draw = Draw::new(1., 0.95, k, 0., seed).unwrap();
                let question = Question { more: None, prompt: (first..first + 70).map(Word).collect(), most: Rows(8), ends: [].into(), draw };
                desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap()
            };
            if company {
                ask(700, 0, 1228);
            }
            let chat = ask(100, 64, 7);
            let mut words = vec![];
            let mut resumed = false;
            while let Some(order) = desk.next(Time(0)) {
                if let Order::Read { chunks, .. } = &order {
                    resumed |= chunks.iter().any(|c| matches!(c,Chunk::Read(p) if p.chat==chat && p.start.is_some() && p.from==Pos(69)));
                }
                let mut letter = Letter::new(&mut card.room);
                let shape = card.part.letter(&order, &mut letter);
                let parts = letter.parts().to_vec();
                let mail = Mail { parts: &parts, bytes: &card.room };
                let m = card.part.memory();
                check_doors(m, &shape, &card.part.steps(&shape));
                let dice = if matches!(shape, Shape::Alone { .. }) { m.note.dice } else { m.sheet.dice };
                let bytes: Vec<_> = (0..shape.asking().len()).flat_map(|row| winner(&mail, dice, row).to_le_bytes()).collect();
                let mut said = card.part.said(&order, &bytes).unwrap();
                for s in &mut said {
                    s.drafts = Drafts { chances: vec![], words: vec![Word(2), Word(1154)], parents: vec![0, 0] };
                }
                for reply in desk.done(order.piece(), said) {
                    if reply.chat == chat {
                        words.extend(reply.words.into_iter().map(|w| w.0));
                    }
                }
            }
            assert_eq!(resumed, repeat);
            assert_eq!(words, expected);
        }
    }
}

// Tie the replay to the actual launch addresses. In a pass, each prompt
// launch reads only one table line and the matching slice of positions.
fn check_doors(m: &muse::Memory, shape: &Shape, steps: &[model::Step]) {
    use model::{Launch, Step};
    let sheet = if matches!(shape, Shape::Alone { .. }) { &m.note } else { &m.sheet };
    let mut layer = 0;
    for step in steps {
        let Step::Run(launch) = step else { continue };
        if !launch.name().starts_with("attention_") {
            continue;
        }
        let prompt = launch.name().starts_with("attention_prompt");
        if !prompt {
            layer += 1;
        }
        let local = layer % 4 != 0;
        assert_eq!(launch.name().ends_with("_window"), local);
        let (pool, tables, places, k) = if local {
            (&m.window, &m.window_tables, sheet.window, layer - 1 - layer / 4)
        } else {
            (&m.common, &m.common_tables, sheet.common, layer / 4 - 1)
        };
        let fields = launch.touches();
        let field = |name: &str| fields.iter().find(|(_, key, _)| *key == name).unwrap().2;
        assert_eq!((field("keys"), field("values")), (pool.keys[k], pool.values[k]));
        if !prompt {
            assert_eq!(field("places"), places.part(0, shape.rows() as u64 * 4), "wrong pool for stores");
        }
        let mut start = 0;
        let mut rows = shape.rows() as u64;
        match shape {
            Shape::Relay { .. } => panic!("single team"),
            Shape::Scored { .. } | Shape::Tower(_) | Shape::Pictures { .. } => panic!("no score settings or pictures in this case"),
            Shape::Pass { chats, .. } if prompt => {
                start = (field("q").at - m.work.q.at) / 8192;
                rows = field("q").bytes / 8192;
                let mut end = 0;
                let (i, chat) = chats
                    .iter()
                    .enumerate()
                    .find(|(_, c)| {
                        end += c.rows as u64;
                        start < end
                    })
                    .unwrap();
                assert_eq!(start + rows, end);
                assert_eq!(field("length"), sheet.length.part(i as u64 * 4, 4));
                assert_eq!(field("table"), tables.lines[chat.line as usize].spot);
                assert_eq!(field("output"), m.work.seen.part(start * 8192, rows * 8192));
            }
            Shape::Pass { .. } => (),
            Shape::Groups { groups, .. } => {
                let bytes = *groups as u64 * 4;
                assert_eq!(field("table"), tables.all);
                assert_eq!(field("starts"), sheet.starts.part(0, bytes + 4));
                assert_eq!(field("whose"), sheet.whose.part(0, bytes));
                assert_eq!(field("length"), sheet.length.part(0, bytes));
                assert_eq!(field("family"), sheet.family.part(0, rows * 4));
            }
            Shape::Alone { .. } => {
                assert_eq!(field("table"), tables.lines.last().unwrap().spot);
                assert_eq!(field("length"), sheet.length.part(0, 4));
                assert_eq!(field("family"), sheet.family.part(0, rows * 4));
            }
        }
        if local {
            assert_eq!(field("angles"), sheet.angles.part(0, shape.rows() as u64 * 512));
            assert_eq!(field("positions"), m.counting.part(start * 4, rows * 4));
        }
    }
    assert_eq!(layer, 52);
    if !shape.asking().is_empty() {
        let (rows, dice, drawn) = match steps.iter().find(|s| matches!(s, Step::Run(Launch::DrawChoose(_) | Launch::DrawPick(_)))).unwrap() {
            Step::Run(Launch::DrawChoose(d)) => (d.rows, d.dice, d.drawn),
            Step::Run(Launch::DrawPick(d)) => (d.rows, d.dice, d.drawn),
            _ => panic!("sampled row without a draw"),
        };
        assert_eq!((rows as usize, dice, drawn), (shape.asking().len(), sheet.dice, m.best));
    }
}

#[test]
#[should_panic(expected = "wrong pool for stores")]
fn sending_window_rows_to_common_places_is_seen() {
    let part = super::share();
    let s = Shape::Groups { rows: 9, groups: 2, asks: vec![], route: layers::dice::Route::Greedy, drafts: muse::Proposal::None };
    let mut steps = part.steps(&s);
    let model::Step::Run(model::Launch::AttentionRoundsWindow(d)) = &mut steps[2] else { panic!("not window attention") };
    d.places = part.memory().sheet.common;
    check_doors(part.memory(), &s, &steps);
}
