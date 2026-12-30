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
