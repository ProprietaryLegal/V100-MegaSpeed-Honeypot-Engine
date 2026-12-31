// SPDX-License-Identifier: Apache-2.0
//! A board that has all forty layers reads a prompt in groups: twenty layers for all pieces, then layer 20's keys, then the prompt's end by itself.
use crate::strangers::{KNOWN, answer, strangers};
use crate::sweep_tests::{Layer, Lies, accept, ask, desk_for, family_for, next, pieces};
use crate::{Policy, Share};
use desk::*;
use model::{Family, Fit, Launch, Letter, Part, Spot, Step, Wishes, numbers};
use std::collections::VecDeque;

fn fit(cards: usize, chats: u8, longest: u32) -> Fit<Share, Policy> {
    let wishes = Wishes { chats: Some(chats), longest: Some(Pos(longest)), pass: Some(Rows(32736)), ..Wishes::default() };
    family_for(cards).fit(33_775_157_248, &wishes).unwrap()
}

fn read(fit: &Fit<Share, Policy>, rows: usize) -> Vec<Order> {
    let mut d = Desk::new(fit.batching.clone(), fit.settings);
    d.arrive(ask(rows, 1), Time(0)).unwrap();
    let mut orders = vec![];
    while !d.is_idle() {
        let order = next(&mut d);
        accept(&mut d, &order);
        orders.push(order);
    }
    orders
}

#[test]
fn a_group_walks_twenty_layers_and_its_end_the_others() {
    let fit = fit(4, 1, 524_288);
    for full in 1..=8 {
        let (packets, rows) = pieces(full);
        let (end, width) = (packets[full], rows.len());
        let orders = read(&fit, rows.iter().sum::<i32>() as usize);
        let sweeps = 20 * (width + 1);
        assert_eq!(orders.len(), sweeps + 1 + 20);
        for (k, order) in orders.iter().enumerate() {
            let Order::Part { work, out, .. } = order else { panic!("a prompt in parts") };
            let [Some(w)] = &work[..] else { panic!("one board has one place for work") };
            assert_eq!((w.first as usize, w.end as usize, w.of as usize), (k, k + 1, orders.len()));
            assert_eq!(*out, (k + 1 == orders.len()).then_some(w.chunk.no));
        }
        for part in &fit.parts {
            let slot = &part.m.slots[0];
            for layer in 0..20 {
                let begin = layer * (width + 1);
                let found = Layer::of(part, &orders[begin..=begin + width], layer, &rows);
                found.check(part, layer, &rows);
                assert!(found.saves.is_empty(), "the prompt is not read to its end yet");
            }
            // Layer 20 needs its keys of all rows before the end, and nothing else of them.
            let mut keys = vec![];
            for step in part.steps(&part.shape(&orders[sweeps])) {
                match step {
                    Step::Run(Launch::AttentionLatentAppend(d)) => {
                        assert_eq!(d.cache, slot.cache[&20]);
                        keys.push(d.rows);
                    }
                    Step::Run(launch) => assert!(!launch.name().starts_with("experts"), "{}", launch.name()),
                    Step::Copy { to, .. } => assert_ne!(to, slot.saved),
                }
            }
            assert_eq!(keys, packets[..full]);
            // Layer i of the last 20 leaves 256 + 127 * (38 - i) rows to those behind it: 510 at layer 36, then 383, 256 and one. The
            // passes are whole stripes of 64, two at least, and one row more where the end has one over.
            let expected = match end {
                512 => [vec![512; 17], vec![384, 256, 128]],
                513 => [vec![513; 17], vec![385, 257, 129]],
                514 => [vec![514; 16], vec![512, 384, 256, 128]],
                515 => [vec![515; 16], vec![512, 384, 256, 128]],
                other => panic!("an end of {other}"),
            }.concat();
            let (mut chosen, mut fetched, mut saves) = (vec![], vec![], vec![]);
            for (k, order) in orders[sweeps + 1..].iter().enumerate() {
                for step in part.steps(&part.shape(order)) {
                    match step {
                        Step::Run(Launch::ExpertsFlashChoose(d)) => chosen.push(d.rows),
                        Step::Run(Launch::ExpertsPrefetchRead(d)) => {
                            let panel = part.m.panels.unwrap();
                            assert_eq!(d.gate.at, panel.at + (20 + k as u64) * (panel.bytes / 40), "layer {}", 20 + k);
                            fetched.push(d.rows);
                        }
                        Step::Run(Launch::AttentionLatentPromptRead(d)) => assert_eq!(d.ring, None, "the end sees no row before it"),
                        // The drafter's own five at the very end.
                        Step::Run(Launch::StateSeed(d)) => assert_eq!((k, d.rows), (19, 5), "the end begins with its words again"),
                        Step::Run(Launch::ExpertsBankChoose(_) | Launch::ExpertsBankBring(_) | Launch::ExpertsBankSweep(_)) => panic!("one chunk needs no bank"),
                        Step::Copy { from, to } if to == slot.saved => saves.push((k, from)),
                        _ => (),
                    }
                }
            }
            assert_eq!((&chosen, &fetched), (&expected, &expected));
            // The next question can go on from here once every layer has the prompt's last rows.
            assert_eq!(saves, [(19, slot.history)]);
        }
    }
}

/// The end's rows lie behind others of their piece, shared by the four cards in another way than those of an end alone.
#[test]
fn the_end_comes_to_the_front_of_the_streams() {
    let fit = fit(4, 1, 524_288);
    // One piece with an end of 512 to 515, a piece that is full to the last row, a second piece, and an end that is a piece of its own.
    for n in [768u64, 2241, 2242, 2243, 4092, 6695, 8181, 4604, 8696] {
        let orders = read(&fit, n as usize);
        let over = 20 * (n.div_ceil(4092) as usize + 1);
        let begin = Lies::behind_the_group(&fit.parts, [&orders[over - 2], &orders[over - 1]], n);
        let now = begin.after(&fit.parts, &orders[over], |_, _, _| ());
        let end = 512 + n % 4;
        let quarter = end.div_ceil(4);
        for (card, part) in fit.parts.iter().enumerate() {
            // Where layer 20 takes them.
            let steps = part.steps(&part.shape(&orders[over + 1]));
            let place = |name: &str| steps.iter().find_map(|step| {
                let all = crate::strangers::touches(step).1;
                all.into_iter().find(|(how, field, _)| *field == name && *how != doors::Use::Out).map(|(_, _, spot)| spot)
            }).unwrap();
            let at = quarter * card as u64;
            let mine = quarter.min(end - at);
            for (field, width) in [("wide", 81920), ("pre", 16)] {
                let spot = place(field);
                assert_eq!(spot.bytes, mine * width, "{n} rows, card {card}, {field}");
                assert!(now.holds(card, spot, field, n - end + at), "{n} rows, card {card}, {field}: {:?}", now.at(card, spot.at, spot.bytes));
            }
        }
    }
}

/// A chat writes while another one is read. Neither takes in what the other has left, and nobody touches what is on its way to the bank.
#[test]
fn a_writer_goes_between_the_parts_of_a_group() {
    for cards in [4, 8] {
        let fit = fit(cards, 2, 65_536);
        for words in [900, 12_800, 36_000] {
            let orders = beside(&fit, words);
            let between = orders.windows(2).filter(|two| matches!(two, [Order::Part { .. }, Order::Write { .. }])).count();
            assert!(between > 20, "only {between} rounds behind a part of the read");
            let found = strangers(&fit.parts, &orders, |_| true);
            let wrong: Vec<_> = found.iter().filter(|((_, takes, wrote), _)| !shared(takes, wrote)).collect();
            assert!(wrong.is_empty(), "{cards} cards, {words} words: a chat's words would hang on another chat: {wrong:?}");
            for part in &fit.parts[..4] {
                let copies = on_their_way(part, &orders);
                assert_eq!(copies > 0, words > 4092, "{cards} cards, {words} words");
            }
        }
    }
}

/// What one chat may find of another one: the experts that lie on the card, how often each was asked for, and what a round throws away.
fn shared(takes: &str, wrote: &str) -> bool {
    let experts = |field: &str| field.starts_with("experts_") && [".cache", ".places", ".history"].iter().any(|of| field.ends_with(of));
    experts(takes) && experts(wrote) || KNOWN.contains(&(takes, wrote)) || (takes, wrote) == ("attention_latent_seek_mixed.blocks", "attention_latent_short.blocks")
}

/// The copies run beside the main queue until a layer's products, or the next layer's first choice, wait for them.
fn on_their_way(part: &Share, orders: &[Order]) -> usize {
    let (mut copies, mut coming) = (0, None::<(Spot, Spot)>);
    for order in orders {
        for step in part.steps(&part.shape(order)) {
            match &step {
                Step::Run(Launch::ExpertsBankBring(d)) => {
                    copies += 1;
                    coming = Some((d.table, d.pool));
                    continue;
                }
                Step::Run(Launch::ExpertsBankSweep(_)) => coming = None,
                Step::Run(Launch::ExpertsBankChoose(d)) if d.piece == 0 => coming = None,
                _ => (),
            }
            let Some((table, pool)) = coming else { continue };
            // A later choice adds a list of its own to the table.
            let choice = matches!(step, Step::Run(Launch::ExpertsBankChoose(_)));
            for (_, field, spot) in crate::strangers::touches(&step).1 {
                assert!(!spot.meets(pool) && (choice || !spot.meets(table)), "piece {}: {field} of {step:?}", order.piece().0);
            }
        }
    }
    assert!(coming.is_none(), "copies that nobody waits for");
    copies
}

fn beside(fit: &Fit<Share, Policy>, words: u32) -> Vec<Order> {
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let text = |n: u32, k: u32| -> std::sync::Arc<[Word]> { (0..n).map(|i| Word(1000 + (i * 7919 + k * 31) % 100_000)).collect() };
    let ask = |prompt, most| Ask {
        question: Question { prompt, most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
        alone: false,
        every_row: false,
    };
    let (mut now, mut turn, mut reader, mut done) = (Time(0), 0, None, false);
    let (mut line, mut orders) = (VecDeque::<Order>::new(), Vec::<Order>::new());
    desk.arrive(ask(text(600, 1), 20_000), now).unwrap();
    while !done {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            orders.push(order.clone());
            line.push_back(order);
        }
        let order = line.pop_front().expect("the desk stands still");
        now = Time(now.0 + if matches!(order, Order::Write { .. }) { 30_000 } else { 90_000 });
        for got in desk.done(order.piece(), answer(&order, &mut turn)) {
            done |= Some(got.chat) == reader && got.finish.is_some();
        }
        if orders.len() > 20 && reader.is_none() {
            reader = Some(desk.arrive(ask(text(words, 2), 8), now).unwrap());
        }
    }
    orders
}

#[test]
fn a_departure_leaves_a_group_that_is_read_to_its_end() {
    let mut d = desk_for(4, 1);
    let first = d.arrive(ask(11256, 1), Time(0)).unwrap();
    let start = next(&mut d);
    assert!(d.leave(first));
    accept(&mut d, &start);
    let second = d.arrive(ask(11256, 1), Time(1)).unwrap();
    // Three pieces: 80 parts, one for layer 20's keys, and the end's twenty layers.
    for index in 1..=100 {
        let order = next(&mut d);
        let Order::Part { work, out, .. } = &order else { panic!("a group must drain") };
        assert!(work.iter().flatten().all(|w| w.chunk.chat == first));
        assert_eq!(out.is_some(), index == 100);
        assert!(accept(&mut d, &order).is_empty());
    }
    // 11,256 less the word before the next, rounded down to 16 and one block back: 11,232.
    let Order::Read { chunks, .. } = next(&mut d) else { panic!("second admission") };
    let [Chunk::Read(p)] = &chunks[..] else { panic!("one chunk") };
    assert_eq!((p.chat, p.from, p.rows), (second, Pos(11232), Rows(24)));
    assert!(matches!(p.start, Some(Start::Slot { at: Pos(11232), .. })));
}

#[test]
fn a_saved_prompt_is_restored_before_a_group_and_each_pass_knows_its_rows() {
    let mut fit = fit(4, 1, 524_288);
    let mut d = Desk::new(fit.batching.clone(), fit.settings);
    // Writing 300 words displaces the live 256-row window. The saved prompt ends at 15,348, so resume one 16-row block before 15,344.
    d.arrive(ask(15348, 300), Time(0)).unwrap();
    while !d.is_idle() {
        let order = next(&mut d);
        accept(&mut d, &order);
    }
    // 8,380 - 512 - 4,092 = 3,776 rows between the first piece and the end. The end is a piece of its own: with it they would be 4,288.
    let chat = d.arrive(ask(15328 + 8380, 1), Time(1)).unwrap();
    let mut orders = vec![];
    while !d.is_idle() {
        let order = next(&mut d);
        accept(&mut d, &order);
        orders.push(order);
    }
    assert_eq!(orders.len(), 80 + 1 + 20);
    let Order::Part { work, .. } = &orders[0] else { panic!("missing resumed group") };
    let p = work[0].as_ref().unwrap().chunk.clone();
    assert_eq!((p.chat, p.from, p.rows), (chat, Pos(15328), Rows(8380)));
    assert_eq!(p.start, Some(Start::Slot { at: Pos(15328), from_copy: true }));
    for (rank, part) in fit.parts.iter_mut().enumerate() {
        // Layers 0 and 2, layer 20's keys and the end's twenty layers: none of these parts needs the n-gram tables, which are not here.
        for (k, order) in orders.iter().enumerate().filter(|(k, _)| matches!(k, 0..3 | 8..12 | 80..)) {
            let mut room = vec![0; part.plan().letter as usize];
            let mut letter = Letter::new(&mut room);
            let shape = part.letter(order, &mut letter);
            let slot = &part.m.slots[0];
            assert_eq!(letter.copies(), if k == 0 { vec![(slot.history, slot.saved)] } else { vec![] }, "rank {rank}, part {k}");
            let posts = letter.parts().to_vec();
            let told = |spot: Spot| {
                let (area, begin) = posts.iter().find(|(s, _)| s.at <= spot.at && spot.end() <= s.end())?;
                let at = begin + (spot.at - area.at) as usize;
                Some(numbers(&room[at..at + spot.bytes as usize]).collect::<Vec<_>>())
            };
            let head = |from, rows| vec![1, from, p.no.0 as i32, 0, order.piece().0 as i32, 0, 0, rows];
            // Every pass of a group brings its own numbers to the place where the programs look for them.
            let passes: Vec<_> = part.steps(&shape).into_iter().filter_map(|step| match step {
                Step::Copy { to, from } if to == part.m.meta => told(from),
                _ => None,
            }).collect();
            let (first, second, end) = (head(15328, 4092), head(19420, 3776), head(23196, 512));
            match k {
                0..80 if k % 4 < 3 => assert_eq!(passes, [[&first, &second, &end][k % 4].clone()]),
                0..80 => assert_eq!(passes, [first, second, end]),
                // The keys of both pieces.
                80 => assert_eq!(passes, [first, second]),
                _ => {
                    assert_eq!((passes, told(part.m.meta)), (vec![], Some(end)));
                    let words: Vec<_> = p.words[23196..].iter().map(|w| w.0 as i32).collect();
                    assert!(told(part.m.ids.part(0, 2048)).is_none_or(|sent| sent == words));
                }
            }
        }
    }
}

#[test]
fn a_group_needs_streams_on_the_board_that_begins() {
    let family = family_for(4);
    // As on two boards (sweep_tests::short_contexts_pay_only_for_groups_they_can_use).
    for (cap, full) in [(768, 0), (769, 1), (4605, 1), (4609, 2), (32000, 8), (524_288, 8)] {
        let wishes = Wishes { chats: Some(1), longest: Some(Pos(cap)), pass: Some(Rows(32736)), ..Wishes::default() };
        let fit = family.fit(33_775_157_248, &wishes).unwrap();
        for part in &fit.parts {
            assert_eq!(part.m.streams.as_ref().map_or(0, |s| s.capacity()), full);
            assert_eq!(part.m.bank.is_some(), full > 0);
        }
    }
}

/// Byte intervals written by the idle probe on one card or host memory, split and cleared whenever a later order overwrites them.
#[derive(Default)]
struct ProbeMarks(std::collections::BTreeMap<u64, (u64, String)>);

impl ProbeMarks {
    fn mark(&mut self, at: u64, end: u64, by: String) {
        if at >= end {
            return;
        }
        self.clear(at, end);
        self.0.insert(at, (end, by));
    }

    fn clear(&mut self, at: u64, end: u64) {
        if at >= end {
            return;
        }
        let cut: Vec<_> = self.0.range(..end).rev().take_while(|(_, (e, _))| *e > at).map(|(&a, (e, w))| (a, *e, w.clone())).collect();
        for (a, e, w) in cut {
            self.0.remove(&a);
            if a < at {
                self.0.insert(a, (at, w.clone()));
            }
            if e > end {
                self.0.insert(end, (e, w));
            }
        }
    }

    fn hits(&self, at: u64, end: u64) -> Vec<(u64, u64, &str)> {
        if at >= end {
            return vec![];
        }
        self.0.range(..end).rev().take_while(|(_, (e, _))| *e > at).map(|(&a, (e, w))| (a.max(at), (*e).min(end), w.as_str())).collect()
    }
}

/// On 4, 8 and 12 cards, with and without pictures, nothing an idle server sends may write into any byte that a later real order of any slot reads:
/// caches (including mirrored layer 20 on board P), tails, target rings, saved states, drafter rings, experts' directory/history/cache, gallery, or lent buffers.
#[test]
fn idle_probe_leaves_every_slot_untouched() {
    use crate::sight::tests::picture;
    use crate::strangers::touches;
    use doors::{On, Use};
    use std::collections::BTreeMap;

    let place = |rank: usize, spot: Spot| match spot.on {
        On::Here => (rank, true),
        On::Peer(p) => (p as usize, true),
        On::Host => (0, false),
    };

    let mut failed = Vec::new();
    for cards in [4usize, 8, 12] {
        for pictures in [false, true] {
            let family = if cards == 12 {
                let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
                crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap()
            } else {
                family_for(cards)
            };
            let family = if pictures { family.planning_pictures() } else { family };
            let room = if cards == 12 { 32 << 30 } else { 33_775_157_248 };
            let wishes = Wishes {
                chats: Some(2),
                longest: Some(Pos(65_536)),
                pass: (cards != 12).then_some(Rows(32_736)),
                ..Wishes::default()
            };
            let fit = family.fit(room, &wishes).unwrap();
            let mut desk = Desk::new(fit.batching.clone(), fit.settings);

            let pic0 = picture(1, 13, 13);
            let pic1 = picture(2, 13, 13);
            let pic2 = picture(3, 13, 13);
            let make = |words: Vec<Word>, shown: Vec<desk::pictures::Named>, most: u32| Ask {
                question: Question {
                    prompt: words.into(),
                    most: Rows(most),
                    ends: [].into(),
                    draw: Draw::Greedy,
                    more: (!shown.is_empty()).then(|| desk::More::with_pictures(None, shown)).flatten(),
                },
                alone: false,
                every_row: false,
            };
            let build_prompt = |len: usize, seed: u32, pic: Option<&desk::pictures::Named>| {
                let mut words: Vec<Word> = (0..len).map(|i| Word(1000 + (i as u32 * 37 + seed * 997) % 90_000)).collect();
                let mut shown = vec![];
                if let Some(p) = pic {
                    words.splice(20..20 + p.picture.cells(), p.words());
                    shown.push(p.clone());
                }
                (words, shown)
            };

            let mut now = Time(0);
            let mut turn = 0u32;
            let mut drain = |desk: &mut Desk<Policy>, now: &mut Time| -> (Vec<Order>, BTreeMap<ChatNo, Vec<Word>>) {
                let mut line = VecDeque::new();
                let mut orders = vec![];
                let mut said = BTreeMap::<ChatNo, Vec<Word>>::new();
                loop {
                    while let Some(Command::Pass(order)) = desk.next_pipeline(*now) {
                        orders.push(order.clone());
                        line.push_back(order);
                    }
                    let Some(order) = line.pop_front() else { break };
                    *now = Time(now.0 + if matches!(order, Order::Write { .. }) { 11_000 } else { 30_000 });
                    for got in desk.done(order.piece(), answer(&order, &mut turn)) {
                        said.entry(got.chat).or_default().extend(got.words);
                    }
                }
                assert!(desk.is_idle());
                (orders, said)
            };

            // Populate both kept slots: slot 0 with a live short turn, slot 1 with > 256 answer words so its saved prompt snapshot is distinct from its live tail.
            let (prompt0, shown0) = build_prompt(320, 1, pictures.then_some(&pic0));
            let chat0 = desk.arrive(make(prompt0.clone(), shown0.clone(), 12), now).unwrap();
            let (_, ans0) = drain(&mut desk, &mut now);

            let (prompt1, shown1) = build_prompt(320, 2, pictures.then_some(&pic1));
            let _chat1 = desk.arrive(make(prompt1.clone(), shown1.clone(), 300), now).unwrap();
            let _ = drain(&mut desk, &mut now);

            // Thirty quiet seconds pass: record every byte written by what the idle server sends to each card.
            now = Time(now.0 + 31_000_000);
            let mut marks: BTreeMap<(usize, bool), ProbeMarks> = BTreeMap::new();
            for rank in 0..fit.parts.len() {
                let sent = runner::probe::sent(&fit.parts, rank).unwrap();
                for &(spot, _) in &sent.parts {
                    marks.entry(place(rank, spot)).or_default().mark(spot.at, spot.end(), format!("rank {rank} probe.letter"));
                }
                for &(to, _) in &sent.copies {
                    marks.entry(place(rank, to)).or_default().mark(to.at, to.end(), format!("rank {rank} probe.copy"));
                }
                for step in &sent.steps {
                    let (door, fields) = touches(step);
                    for (how, field, spot) in fields {
                        if !matches!(how, Use::In) && spot.bytes > 0 {
                            marks.entry(place(rank, spot)).or_default().mark(spot.at, spot.end(), format!("rank {rank} probe.{door}.{field}"));
                        }
                    }
                }
            }

            // Follow-up 1: live resume on slot 0 (reuses cached pic0 when pictures are on, plus a fresh picture and writes/guesses).
            let mut live0 = prompt0.clone();
            live0.extend_from_slice(&ans0[&chat0]);
            live0.extend((0..16).map(|i| Word(50_000 + i)));
            let mut live0_shown = shown0.clone();
            if pictures {
                let at = live0.len();
                live0.extend(pic2.words());
                live0_shown.push(pic2.clone());
                assert!(live0.len() > at);
            }
            desk.arrive(make(live0, live0_shown, 16), now).unwrap();
            let (follow0, _) = drain(&mut desk, &mut now);
            let resumed0 = follow0.iter().find_map(|o| crate::share::prompt(o, 0).map(|(p, ..)| p)).expect("slot 0 follow-up prompt");
            assert_eq!(resumed0.slot, SlotNo(0), "{cards} cards, pictures={pictures}");
            assert!(matches!(resumed0.start, Some(Start::Slot { from_copy: false, .. })), "{cards} cards, pictures={pictures}: {:?}", resumed0.start);

            // Follow-up 2: saved-prompt resume on slot 1 (branches from Turn 1's prompt after > 256 words displaced the live ring).
            let mut saved1 = prompt1.clone();
            saved1.extend((0..16).map(|i| Word(60_000 + i)));
            desk.arrive(make(saved1, shown1.clone(), 16), now).unwrap();
            let (follow1, _) = drain(&mut desk, &mut now);
            let resumed1 = follow1.iter().find_map(|o| crate::share::prompt(o, 0).map(|(p, ..)| p)).expect("slot 1 follow-up prompt");
            assert_eq!(resumed1.slot, SlotNo(1), "{cards} cards, pictures={pictures}");
            assert!(matches!(resumed1.start, Some(Start::Slot { from_copy: true, .. })), "{cards} cards, pictures={pictures}: {:?}", resumed1.start);

            // Follow-up 3: when pictures are enabled, a fresh prompt reusing pic0 (cached before the idle probe) reads directly from the gallery without Order::See.
            let mut follow_pic = vec![];
            if pictures {
                let (reuse_prompt, reuse_shown) = build_prompt(400, 4, Some(&pic0));
                desk.arrive(make(reuse_prompt, reuse_shown, 4), now).unwrap();
                let (orders, _) = drain(&mut desk, &mut now);
                assert!(orders.iter().all(|o| !matches!(o, Order::See { .. })), "{cards} cards: pic0 should come from the pre-probe gallery");
                follow_pic = orders;
            }

            // Follow-up 4: a long text prompt (> 3 chunks) exercising streams/bank/lent buffers.
            let (long_prompt, long_shown) = build_prompt(12_800, 3, None);
            desk.arrive(make(long_prompt, long_shown, 8), now).unwrap();
            let (follow_long, _) = drain(&mut desk, &mut now);

            let follow_ups: Vec<Order> = follow0.into_iter().chain(follow1).chain(follow_pic).chain(follow_long).collect();

            // Replay all follow-up orders across every rank, checking every byte read against probe marks.
            let mut violations = BTreeMap::<String, String>::new();
            let mut saw_cache = false;
            let mut saw_ring = false;
            let mut saw_drafter = false;
            let mut saw_saved = false;
            let mut saw_experts_dir = false;
            let mut saw_gallery = false;
            let mut saw_lent = false;

            for order in &follow_ups {
                for (rank, part) in fit.parts.iter().enumerate() {
                    let shape = part.shape(order);
                    let steps = part.steps(&shape);

                    // Clear probe marks on the order's own letter-written input slots (which Runner::post overwrites before steps run).
                    let clear_spot = |marks: &mut BTreeMap<(usize, bool), ProbeMarks>, s: Spot| {
                        if let Some(m) = marks.get_mut(&place(rank, s)) {
                            m.clear(s.at, s.end());
                        }
                    };
                    clear_spot(&mut marks, part.m.head);
                    if let Some(r) = &shape.run {
                        if part.m.stage.layers().start == 0 || matches!(r.job, crate::share::Job::Write | crate::share::Job::Last { .. }) {
                            clear_spot(&mut marks, part.m.ids.part(0, r.rows as u64 * 4));
                        }
                        for (take, spot) in part.engram(r).into_iter().zip(part.m.features) {
                            if take {
                                clear_spot(&mut marks, spot.part(0, r.rows as u64 * crate::family::FEATURES));
                            }
                        }
                        if r.begin && r.seen {
                            clear_spot(&mut marks, part.m.read.kinds.part(0, r.rows as u64));
                        }
                    }
                    if let Some(step) = desk::Overlap::of(order) && let Some(space) = &part.m.assist {
                        for w in step.0[..3].iter().flatten().filter(|w| w.first < w.end) {
                            clear_spot(&mut marks, space.meta[w.chunk.no.0 as usize % 3]);
                            if part.m.stage == crate::Stage::X && w.first == 0 {
                                clear_spot(&mut marks, part.m.ids);
                                clear_spot(&mut marks, space.rows[w.chunk.no.0 as usize % 3].kinds);
                            }
                        }
                        if part.m.stage == crate::Stage::X {
                            for (of, dest) in crate::share::needed(&step).into_iter().zip(part.m.features) {
                                if of.is_some() {
                                    clear_spot(&mut marks, dest);
                                }
                            }
                        }
                    }
                    for step in &steps {
                        if let Step::Copy { to, from } = step && *to == part.m.meta {
                            clear_spot(&mut marks, *from);
                        }
                    }

                    // A saved-prompt resume issues letter.copy(slot.history, slot.saved), which reads slot.saved and writes slot.history.
                    let restored_slot = if let Some(step) = desk::Overlap::of(order)
                        && part.m.stage == crate::Stage::X
                        && step.opens()
                    {
                        step.0[0].as_ref().filter(|w| matches!(w.chunk.start, Some(Start::Slot { from_copy: true, .. }))).map(|w| w.chunk.slot.0 as usize)
                    } else if shape.run.as_ref().is_some_and(|r| r.begin) {
                        crate::share::prompt(order, rank / 4)
                            .map(|(p, ..)| p)
                            .filter(|p| matches!(p.start, Some(Start::Slot { from_copy: true, .. })))
                            .map(|p| p.slot.0 as usize)
                    } else {
                        None
                    };
                    if let Some(slot_idx) = restored_slot {
                        saw_saved = true;
                        let slot = &part.m.slots[slot_idx];
                        if let Some(m) = marks.get(&place(rank, slot.saved)) {
                            for (a, e, by) in m.hits(slot.saved.at, slot.saved.end()) {
                                violations.entry(format!("rank {rank} letter.copy(saved) <- {by}")).or_insert_with(|| {
                                    format!("piece {} slot {slot_idx}: bytes {}..{}", order.piece().0, a - slot.saved.at, e - slot.saved.at)
                                });
                            }
                        }
                        clear_spot(&mut marks, slot.history);
                    }

                    for step in &steps {
                        let (door, fields) = touches(step);
                        for (how, field, spot) in &fields {
                            if spot.bytes == 0 || !matches!(how, Use::In | Use::InOut) {
                                continue;
                            }
                            if door.starts_with("attention_") && *field == "cache" { saw_cache = true; }
                            if door.starts_with("attention_") && *field == "ring" { saw_ring = true; }
                            if door.starts_with("draft_") && *field == "ring" { saw_drafter = true; }
                            if door.starts_with("experts_") && matches!(*field, "places" | "history") { saw_experts_dir = true; }
                            if door == "vision_flash_over" && *field == "kept" { saw_gallery = true; }
                            if part.m.bank.as_ref().is_some_and(|b| spot.meets(b.pool) || spot.meets(b.table))
                                || part.m.assist.as_ref().is_some_and(|a| a.rows.iter().any(|r| spot.meets(r.wide)))
                            {
                                saw_lent = true;
                            }
                            if let Some(m) = marks.get(&place(rank, *spot)) {
                                for (a, e, by) in m.hits(spot.at, spot.end()) {
                                    violations.entry(format!("rank {rank} {door}.{field} <- {by}")).or_insert_with(|| {
                                        format!("piece {}: bytes {}..{} of {}", order.piece().0, a - spot.at, e - spot.at, spot.bytes)
                                    });
                                }
                            }
                        }
                        for (how, _, spot) in &fields {
                            if matches!(how, Use::Out) && spot.bytes > 0 {
                                clear_spot(&mut marks, *spot);
                            }
                        }
                    }
                }
            }

            assert!(saw_cache && saw_ring && saw_drafter && saw_saved && saw_lent,
                "{cards} cards, pictures={pictures}: follow-ups did not read all kept state (cache={saw_cache}, ring={saw_ring}, drafter={saw_drafter}, saved={saw_saved}, lent={saw_lent})");
            if cards != 12 {
                assert!(saw_experts_dir, "{cards} cards: follow-ups did not read experts directory/history");
            }
            if pictures {
                assert!(saw_gallery, "{cards} cards: follow-ups did not read gallery");
            }

            if !violations.is_empty() {
                failed.push(format!(
                    "{cards} cards, pictures={pictures}: {} distinct sites (first: {:?})",
                    violations.len(),
                    violations.iter().next()
                ));
            }
        }
    }
    assert!(failed.is_empty(), "idle probe wrote bytes read by later real orders:\n{}", failed.join("\n"));
}
