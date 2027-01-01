// SPDX-License-Identifier: Apache-2.0
//! A board that has all forty layers reads a prompt in groups: twenty layers for all pieces, then layer 20's keys, then the prompt's end by itself.
use crate::keeper::Works;
use crate::strangers::{KNOWN, answer, strangers};
use crate::sweep_tests::{Layer, Lies, accept, ask, desk_for, family_for, next, pieces};
use crate::{Policy, Share};
use desk::*;
use model::{Family, Fit, Launch, Letter, Part, Spot, Step, Wishes, numbers};
use pack::deepseek::words::QUARTER;
use std::collections::VecDeque;

pub(crate) fn fit(cards: usize, chats: u8, longest: u32) -> Fit<Share, Policy> {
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

/// `honeypot check` asks each card about every round that it would record or launch. A round names all places of experts at once, and between them prompts work: with that name alone
/// it would look out of order.
#[test]
fn every_round_is_in_order_beside_lent_places() {
    for cards in [4, 8] {
        let fit = fit(cards, 1, 524_288);
        for part in &fit.parts {
            let shapes: Vec<_> = part.recorded().into_iter().chain(part.others()).collect();
            shapes.iter().for_each(|shape| part.audit(shape).unwrap_or_else(|why| panic!("{cards} cards, {shape:?}: {why}")));
            assert!(shapes.iter().any(|shape| part.plan().audit(&part.steps(shape)).is_err_and(|why| why.contains("`cache`"))), "{cards} cards lend no place");
        }
    }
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
                        Step::Run(Launch::StateSeedStamp(d)) => assert_eq!((k, d.rows), (19, 5), "the end begins with its words again"),
                        Step::Run(Launch::ExpertsBankChoose(_) | Launch::ExpertsBankBring(_) | Launch::ExpertsBankRest(_)) => panic!("one chunk needs no bank"),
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

#[test]
fn a_writer_goes_between_the_parts_of_a_group() {
    check_company(4);
}

#[test]
fn a_writer_goes_between_the_parts_of_a_group_on_two_boards() {
    check_company(8);
}

/// A chat writes while another one is read. Neither takes in what the other has left, and nobody touches what is on its way to the bank.
fn check_company(cards: usize) {
    let fit = fit(cards, 2, 65_536);
    for words in [900, 12_800, 36_000] {
        let orders = beside(&fit, words);
        let between = orders.windows(2).filter(|two| matches!(two, [Order::Part { .. }, Order::Write { .. }])).count();
        assert!(between > 20, "only {between} rounds behind a part of the read");
        let found = strangers(&fit.parts, &orders, |_| true);
        let wrong: Vec<_> = found.iter().filter(|((_, takes, wrote), _)| !shared(takes, wrote)).collect();
        assert!(wrong.is_empty(), "{words} words: a chat's words would hang on another chat: {wrong:?}");
        for part in &fit.parts[..4] {
            assert_eq!(on_their_way(part, &orders) > 0, words > 4092, "{words} words");
        }
    }
}

/// What one chat may find of another one: the experts that lie on the card, how often each was asked for, what the start measured, and what a round throws away.
fn shared(takes: &str, wrote: &str) -> bool {
    let experts = |field: &str| field.starts_with("experts_") && [".cache", ".places", ".history"].iter().any(|of| field.ends_with(of));
    // The times lie at the head of the mailbox, in twelve words that no request and no answer touches.
    let times = |field: &str| field.starts_with("experts_split_") && [".processor", ".links"].iter().any(|of| field.ends_with(of));
    // The first card tells the host what a prompt has left of the experts.
    let left = takes == "copy.from" && !wrote.ends_with(".cache");
    (experts(takes) || left) && experts(wrote)
        || times(takes) && wrote.starts_with("experts_") && wrote.ends_with(".mail")
        || KNOWN.contains(&(takes, wrote))
        || (takes, wrote) == ("attention_latent_seek_mixed.blocks", "attention_latent_short.blocks")
}

/// The host keeps the account of the experts while a chat writes. For that the first card tells it after every part of a prompt which experts lie where, and how
/// often each was used. Three orders can be in line, and each has its own place for this in the mailbox.
#[test]
fn the_first_card_tells_what_a_prompt_has_left() {
    let fit = fit(4, 2, 65_536);
    let orders = beside(&fit, 12_800);
    let mail = fit.parts[3].host_range().unwrap().end;
    // 32 words, 4,092 rows with six routes and their weights, as many of 2,560 words in and out, and the choices of 40 layers in four orders.
    let behind = 32 + 4092 * 12 + 2 * 4092 * 2560 + 4 * 40 * 36;
    let (mut reads, mut writes) = (0, 0);
    for order in &orders {
        for (rank, part) in fit.parts.iter().enumerate() {
            let steps = part.steps(&part.shape(order));
            let found: Vec<_> = steps.iter().filter_map(|step| match step {
                Step::Copy { to, .. } if to.on == doors::On::Host && to.at >= mail => Some((to.at, to.bytes)),
                _ => None,
            }).collect();
            let place = mail + 4 * (behind + order.piece().0 % 4 * 2 * 40 * 384);
            let tells = rank == 0 && matches!(order, Order::Part { .. } | Order::Read { .. });
            assert_eq!(found, if tells { vec![(place, 61_440), (place + 61_440, 61_440)] } else { vec![] }, "rank {rank}, {:?}", order.piece());
            if tells {
                assert!(matches!(steps[steps.len() - 2..], [Step::Copy { .. }, Step::Copy { .. }]), "behind all others");
            }
        }
        match order {
            Order::Write { .. } => writes += 1,
            _ => reads += 1,
        }
    }
    assert!(reads > 20 && writes > 20, "{reads} parts of prompts and {writes} rounds");
}

/// Copies run beside the main queue from the step that sends for them until a product waits for them: the first products for gate and up, the
/// second ones for down. Meanwhile no step of the main queue touches where they land, and none gives their list another meaning.
fn on_their_way_steps(part: &Share, orders: &[Order]) -> (usize, [Option<Spot>; 2], runner::bank::BankOrder) {
    let mut copies = 0;
    let mut coming = [None::<Spot>; 2];
    let mut lists = std::collections::HashSet::new();
    let mut bank_order = runner::bank::BankOrder::default();
    for order in orders {
        for step in part.steps(&part.shape(order)) {
            let Step::Run(launch) = &step else {
                let Step::Copy { to, from } = &step else { unreachable!() };
                assert!(coming.iter().flatten().all(|spot| !spot.meets(*to) && !spot.meets(*from)));
                continue;
            };
            // What a step uses of the bank.
            let mut uses = None;
            match launch {
                Launch::ExpertsBankBring(d) => {
                    copies += 1;
                    assert!(lists.contains(&d.arrivals), "nobody has chosen them");
                    let halves = if d.half == 2 { 0..2 } else { d.half as usize..d.half as usize + 1 };
                    let planes = runner::bank::pool_halves(d.pool, d.width as u64);
                    bank_order.beside_bring(d.pool, d.width as u64, halves.clone());
                    for half in halves {
                        coming[half] = Some(planes[half]);
                    }
                    continue;
                }
                Launch::ExpertsBankChoose(d) => _ = lists.insert(d.arrivals),
                Launch::ExpertsBankRest(d) => _ = lists.insert(d.arrivals),
                Launch::ExpertsBankGate(d) => (coming[0], uses) = (None, Some(runner::bank::pool_halves(d.pool, d.width as u64)[0])),
                Launch::ExpertsBankDown(d) => (coming[1], uses) = (None, Some(runner::bank::pool_halves(d.pool, d.width as u64)[1])),
                Launch::ExpertsBankKeep(d) => uses = Some(runner::bank::pool_halves(d.pool, d.width as u64)[d.half as usize]),
                _ => (),
            }
            let bank = |field: &str| field == "pool";
            for spot in crate::strangers::touches_on(part, &step).1.into_iter().filter(|(_, field, _)| !bank(field)).map(|(_, _, spot)| spot).chain(uses) {
                assert!(coming.iter().flatten().all(|to| !to.meets(spot)), "piece {}: {spot:?} of {step:?}", order.piece().0);
            }
        }
    }
    (copies, coming, bank_order)
}

fn on_their_way(part: &Share, orders: &[Order]) -> usize {
    let (copies, coming, _) = on_their_way_steps(part, orders);
    assert_eq!(coming, [None; 2], "copies that nobody waits for");
    copies
}

pub(crate) fn beside(fit: &Fit<Share, Policy>, words: u32) -> Vec<Order> {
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
    // A letter says what the processor's work costs, and that stands in the exchange.
    let words: Vec<_> = (0..crate::processor::service::BYTES as usize / 4).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
    fit.parts[3].keepers[0].bind(words.leak()).unwrap();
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
                // The four cards meet with the first one's, once the processor has the rows of its experts.
                0..80 => assert_eq!(passes, [first.clone(), first, second, end]),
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

/// A follow-up of a few words is to leave the experts that a chat has gathered where no round works. Every step of its orders is looked at (`Share::audit`), for every number of rows.
#[test]
fn short_prompts_leave_the_other_experts() {
    let fit = fit(4, 2, 524_288);
    let lent = |part: &Share, works| part.m.hand.as_ref().unwrap().beside(works).unwrap().iter().map(|spot| spot.bytes / QUARTER as u64).sum::<u64>();
    // MEASURED on a plan for one chat: of 718 lent places a card works in 24 for 64 rows and in 64 for 767.
    let (all, keys) = (lent(&fit.parts[0], Works::Round), lent(&fit.parts[0], Works::Everywhere));
    for (rows, most) in [(1, 40), (64, 40), (65, 100), (767, 100), (768, all), (4092, all)] {
        let stay = lent(&fit.parts[0], Works::Rows(rows));
        assert!(stay + most >= all, "for {rows} rows experts stay in {stay} of {all} lent places");
        // Where a chat's keys would be if it were longer they stay in any case.
        assert_eq!(stay == keys, rows > 767);
        assert!(fit.parts.iter().all(|part| lent(part, Works::Rows(rows)) == stay));
    }
    std::thread::scope(|scope| {
        for part in 0..4 {
            let fit = &fit;
            scope.spawn(move || {
                for rows in (1 + part..768).step_by(4) {
                    for order in read(fit, rows) {
                        for part in &fit.parts {
                            part.steps(&part.shape(&order));
                        }
                    }
                }
            });
        }
    });
}

/// The drafter's programs work with the experts that are there, and the card is told once which of them its router names by which number.
#[test]
fn the_drafter_has_only_the_experts_that_are_asked_for() {
    for part in &fit(4, 1, 524_288).parts {
        let (mut routers, mut ups, mut downs) = (vec![], vec![], vec![]);
        for step in part.steps(&part.recorded()[0]) {
            match step {
                Step::Run(Launch::DraftSparkOpen(d)) => routers.push(Spot { bytes: d.bias.end() - d.router.at, ..d.router }),
                Step::Run(Launch::DraftSparkUp(d)) => ups.push((d.experts, d.codes.bytes, d.scales.at == d.codes.end())),
                Step::Run(Launch::DraftSparkDown(d)) => downs.push((d.experts, d.codes.bytes, d.scales.at == d.codes.end())),
                _ => (),
            }
        }
        // 128 less 9, 28 and 59: a byte holds two of a matrix' 1,152 x 5,120 or 5,120 x 576 numbers.
        assert_eq!(ups, [119, 100, 69].map(|n| (n, n as u64 * 1152 * 5120 / 2, true)));
        assert_eq!(downs, [119, 100, 69].map(|n| (n, n as u64 * 5120 * 576 / 2, true)));
        assert_eq!(routers, part.m.guessers.iter().map(crate::guessers::Guessers::router).collect::<Vec<_>>());
    }
}

/// On two boards, a short prompt can begin on the first board in the same order that hands a parked group over to the second (`Turn::Send`).
/// That order works in all lent places (`Works::Everywhere`), so `Share::steps` must audit it as such and not as `Works::Rows`.
#[test]
fn a_short_prompt_beside_a_groups_hand_off_is_in_order() {
    let fit = fit(8, 2, 65_536);
    let mut d = Desk::new(fit.batching.clone(), fit.settings);
    let text = |n: usize, salt: u32| Ask {
        question: Question {
            prompt: (0..n).map(|i| Word(1000 + (i as u32 * 7919 + salt * 31) % 100_000)).collect(),
            most: Rows(1),
            ends: [].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    };
    d.arrive(text(10_000, 1), Time(0)).unwrap();
    d.arrive(text(100, 2), Time(0)).unwrap();
    let mut paired = false;
    while !d.is_idle() {
        let order = next(&mut d);
        if let Order::Part { work, .. } = &order
            && let [Some(first), Some(last)] = &work[..]
            && first.chunk.rows.0 <= 767
            && last.first == 0
            && crate::read::sweep::Group::is(&last.chunk)
        {
            paired = true;
            for part in &fit.parts {
                part.steps(&part.shape(&order));
            }
        }
        accept(&mut d, &order);
    }
    assert!(paired, "no order paired Turn::Send with a short prompt");
}

/// When a client leaves during the first group of a multi-group prompt, layer 0's head start
/// (`Group::follows(19)`) is still on its way on the beside queue behind `Turn::Over`/`Turn::Send`:
/// no main-queue step may touch it, and the runner's `BankOrder` must force the carrier to wait on
/// both halves' `come` events before writing into `bank.pool` (while leaving non-bank copies free).
#[test]
fn a_groups_copies_all_arrive_before_it_ends() {
    use runner::bank::{Writer, pool_halves};
    std::thread::scope(|all| {
        for cards in [4, 8] {
            all.spawn(move || {
                let fit = fit(cards, 2, 65_536);
                let mut d = Desk::new(fit.batching.clone(), fit.settings);
                let chat = d.arrive(ask(40_000, 1), Time(0)).unwrap();
                let first = next(&mut d);
                assert!(d.leave(chat));
                accept(&mut d, &first);
                let mut orders = vec![first];
                while !d.is_idle() {
                    let order = next(&mut d);
                    accept(&mut d, &order);
                    orders.push(order);
                }
                let part = &fit.parts[0];
                let bank = part.m.bank.expect("board 0 has a bank");
                let [up, down] = pool_halves(bank.pool, bank.width);
                let (copies, mut coming, mut order) = on_their_way_steps(part, &orders);
                assert!(copies > 0, "{cards} cards: expected bank copies");
                assert_eq!(coming, [Some(up), Some(down)], "{cards} cards: expected layer-0 head start in flight");
                assert_eq!([order.writer(0), order.writer(1)], [Writer::Beside, Writer::Beside]);

                // Carrier copies outside bank.pool (e.g. own places) do not wait and do not clear pending halves.
                let own = part.m.pool.unwrap().place(fit.parts.last().unwrap().keepers[0].places.own.start.into());
                assert_eq!(order.carrier_copy(own.part(0, 256 << 10)), [false, false]);
                assert_eq!([order.writer(0), order.writer(1)], [Writer::Beside, Writer::Beside]);

                // A straddling copy across the Up/Down boundary waits on both halves at once.
                let mut straddle_order = order;
                let straddle = Spot { on: bank.pool.on, at: up.end() - (128 << 10), bytes: 256 << 10 };
                assert_eq!(straddle_order.carrier_copy(straddle), [true, true]);

                // Separate copies into Up then Down each wait on their half's come event once, clearing `coming`.
                let wait_up = order.carrier_copy(up.part(0, 256 << 10));
                assert_eq!(wait_up, [true, false]);
                if wait_up[0] {
                    coming[0] = None;
                }
                assert_eq!(order.carrier_copy(up.part(256 << 10, 256 << 10)), [false, false]);
                let wait_down = order.carrier_copy(down.part(0, 256 << 10));
                assert_eq!(wait_down, [false, true]);
                if wait_down[1] {
                    coming[1] = None;
                }
                assert_eq!(coming, [None; 2], "{cards} cards: carrier left an un-waited beside copy");
            });
        }
    });
}

#[test]
fn adding_card_memory_never_breaks_grouped_plan_fit() {
    let wishes = Wishes { chats: Some(3), longest: Some(Pos(524_288)), pass: Some(Rows(32_736)), ..Wishes::default() };
    let smaller = 32_434_173_664u64;
    let larger = smaller + 256;
    assert!(
        family_for(8).fit(smaller, &wishes).is_ok(),
        "smaller card memory ({smaller} bytes) must fit"
    );
    family_for(8)
        .fit(larger, &wishes)
        .unwrap_or_else(|why| panic!("adding 256 bytes of card memory ({smaller} -> {larger}) broke fit: {why}"));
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
                            if part.m.bank.as_ref().is_some_and(|b| spot.meets(b.pool) || spot.meets(b.head))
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

fn exl3_specs_for(stage: pack::deepseek::Stage, native: usize, tr_words: usize) -> std::collections::BTreeMap<usize, pack::deepseek::LayerExl3> {
    stage
        .layers()
        .map(|i| (i, pack::deepseek::LayerExl3 { native, held: 384 - native, tr_words }))
        .collect()
}

/// On an eight-card EXL3 pack, all four TP4 ranks on a board must agree on every layer's
/// `(native, held)` partition and paired lanes (0/1 and 2/3, which share `[5,5,4,4]`/`[4,4,5,5]`
/// block counts) must agree on `tr_words`.
#[test]
fn deepseek_read_rejects_mismatched_exl3_ranks() {
    use pack::{Rank, deepseek::{Image, LayerExl3, Stage}};

    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let obj = root.at("config").object().unwrap();
    let sizes = crate::Sizes::read(obj).unwrap();
    let digest = include_str!("../tests/index.sha256").trim();

    let make_exl3_head = |r: usize, specs: std::collections::BTreeMap<usize, LayerExl3>| {
        let rank = Rank::new(r, 8).unwrap();
        Image::with_exl3(&sizes, rank, specs).unwrap().reserved_head(obj.clone(), digest).unwrap()
    };

    // Baseline: consistent eight-card EXL3 heads load cleanly.
    let base: Vec<_> = (0..8)
        .map(|r| {
            let stage = Stage::of(Rank::new(r, 8).unwrap()).unwrap();
            make_exl3_head(r, exl3_specs_for(stage, 180, 120_000_000))
        })
        .collect();
    let refs: Vec<_> = base.iter().collect();
    crate::DeepSeek::read(&refs).expect("consistent EXL3 heads must read");

    // 1) Rank 1 on Board 0 disagrees with Rank 0 on layer 0's (native, held) split.
    let mut bad_split = base.clone();
    let mut r1_specs = exl3_specs_for(Stage::First, 180, 120_000_000);
    r1_specs.insert(0, LayerExl3 { native: 120, held: 264, tr_words: 150_000_000 });
    bad_split[1] = make_exl3_head(1, r1_specs);
    let bad_split_refs: Vec<_> = bad_split.iter().collect();
    let split_err = crate::DeepSeek::read(&bad_split_refs).err().expect("mismatched EXL3 split must be refused");
    assert!(
        split_err.contains("layer 0") && split_err.contains("rank 0") && split_err.contains("rank 1"),
        "refusal must name layer and ranks: {split_err}"
    );

    // 2) Paired lanes 0 and 1 on Board 0 share identical block counts, so disagreeing tr_words is invalid.
    let mut bad_words = base;
    let mut r1_words = exl3_specs_for(Stage::First, 180, 120_000_000);
    r1_words.insert(0, LayerExl3 { native: 180, held: 204, tr_words: 120_020_480 });
    bad_words[1] = make_exl3_head(1, r1_words);
    let bad_words_refs: Vec<_> = bad_words.iter().collect();
    let words_err = crate::DeepSeek::read(&bad_words_refs).err().expect("mismatched paired tr_words must be refused");
    assert!(
        words_err.contains("layer 0") && words_err.contains("rank 0") && words_err.contains("rank 1"),
        "refusal must name layer and ranks: {words_err}"
    );
}

/// A full-384 EXL3 layer (`native == 0, held == 384`) must be refused by `LayerExl3::check`
/// and `Image::with_exl3` before packing or serving, matching `doors.def`'s `slots: 1..=384`.
#[test]
fn zero_native_exl3_layer_is_either_refused_at_read_or_fits() {
    use pack::{Rank, deepseek::{Image, LayerExl3, Stage}};

    let err = LayerExl3 { native: 0, held: 384, tr_words: 200_000_000 }.check().unwrap_err().to_string();
    assert!(err.contains("1..=383"), "refusal must say what is wanted: {err}");

    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let obj = root.at("config").object().unwrap();
    let sizes = crate::Sizes::read(obj).unwrap();
    let digest = include_str!("../tests/index.sha256").trim();

    let mut heads = Vec::with_capacity(8);
    for r in 0..8 {
        let rank = Rank::new(r, 8).unwrap();
        let stage = Stage::of(rank).unwrap();
        let mut specs = exl3_specs_for(stage, 180, 120_000_000);
        if stage == Stage::First {
            specs.insert(0, LayerExl3 { native: 0, held: 384, tr_words: 200_000_000 });
        }
        let Ok(image) = Image::with_exl3(&sizes, rank, specs) else {
            return; // Refused cleanly at pack/image validation.
        };
        heads.push(image.reserved_head(obj.clone(), digest).unwrap());
    }
    let refs: Vec<_> = heads.iter().collect();
    let Ok(family) = crate::DeepSeek::read(&refs) else {
        return; // Refused cleanly at DeepSeek::read.
    };
    family
        .fit(40 << 30, &Wishes { chats: Some(1), longest: Some(Pos(4096)), ..Wishes::default() })
        .expect("EXL3 pack with native=0 accepted by Image::with_exl3 and DeepSeek::read failed DeepSeek::fit");
}

/// `LayerExl3::check` must enforce the door limit (`1..=536870912` in `kernels/experts/doors.def`)
/// so damaged headers are refused cleanly before `Exl3Layer::new` on `fit`.
#[test]
fn exl3_header_rejects_out_of_range_trellis_words() {
    use pack::{Rank, deepseek::{Image, LayerExl3, Stage}};

    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let obj = root.at("config").object().unwrap();
    let sizes = crate::Sizes::read(obj).unwrap();
    let digest = include_str!("../tests/index.sha256").trim();

    let above_door_err = LayerExl3 { native: 180, held: 204, tr_words: 536_870_913 }.check();
    let above_door = above_door_err.is_ok();
    if let Err(err) = above_door_err {
        assert!(err.to_string().contains("1..=536870912"), "refusal must say what is wanted: {err}");
    }
    let above_i32 = LayerExl3 { native: 180, held: 204, tr_words: (i32::MAX as usize) + 1 }.check().is_ok();

    let mut fit_panicked = false;
    if above_i32 {
        let heads: Vec<_> = (0..8)
            .map(|r| {
                let rank = Rank::new(r, 8).unwrap();
                let stage = Stage::of(rank).unwrap();
                let mut specs = exl3_specs_for(stage, 180, 120_000_000);
                if stage == Stage::First {
                    specs.insert(0, LayerExl3 { native: 180, held: 204, tr_words: (i32::MAX as usize) + 1 });
                }
                Image::with_exl3(&sizes, rank, specs)
                    .unwrap()
                    .reserved_head(obj.clone(), digest)
                    .unwrap()
            })
            .collect();
        let refs: Vec<_> = heads.iter().collect();
        if let Ok(family) = crate::DeepSeek::read(&refs) {
            fit_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = family.fit(64 << 30, &Wishes { chats: Some(1), longest: Some(Pos(4096)), ..Wishes::default() });
            }))
            .is_err();
        }
    }

    assert!(
        !above_door && !above_i32 && !fit_panicked,
        "damaged EXL3 tr_words header was not refused: above_door_accepted={above_door}, above_i32_accepted={above_i32}, fit_panicked_in_Exl3Layer={fit_panicked}"
    );
}

/// For resident staged DeepSeek packs (8-card EXL3 and 12-card), `DeepSeek::fit(room, wishes)`
/// must check the full `model::block_bytes` (`runner::probe::block_bytes`: staged rail buffers
/// plus `PROBE_TAIL` rounded up to 2 MiB) that `Bare::lay_with` allocates.
#[test]
fn resident_staged_fit_covers_runner_block_bytes() {
    use pack::{Rank, deepseek::{Image, Stage}};

    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let obj = root.at("config").object().unwrap();
    let sizes = crate::Sizes::read(obj).unwrap();
    let digest = include_str!("../tests/index.sha256").trim();
    let wishes = Wishes { chats: Some(1), longest: Some(Pos(4096)), ..Wishes::default() };

    let heads8: Vec<_> = (0..8)
        .map(|r| {
            let rank = Rank::new(r, 8).unwrap();
            let stage = Stage::of(rank).unwrap();
            Image::with_exl3(&sizes, rank, exl3_specs_for(stage, 180, 120_000_000))
                .unwrap()
                .reserved_head(obj.clone(), digest)
                .unwrap()
        })
        .collect();
    let refs8: Vec<_> = heads8.iter().collect();
    let f8_exl3 = crate::DeepSeek::read(&refs8).unwrap();
    let f12 = crate::DeepSeek::with_planes(obj).unwrap();

    let mut overflows = Vec::new();
    for (label, family, cards) in [("8-card EXL3", &f8_exl3, 8usize), ("12-card DeepSeek", &f12, 12usize)] {
        let wide = family.fit(64 << 30, &wishes).unwrap();
        let max_here = wide.parts.iter().map(|p| p.plan().here).max().unwrap();
        let max_block = wide
            .parts
            .iter()
            .enumerate()
            .map(|(r, p)| runner::probe::block_bytes(p, r, cards).unwrap())
            .max()
            .unwrap();
        assert!(max_block > max_here, "{label}: expected staged rails + probe tail to exceed plan.here");

        // Fit with room equal to max(plan.here): Bare::lay_with will still allocate max_block > room.
        if let Ok(tight) = family.fit(max_here, &wishes) {
            for (r, p) in tight.parts.iter().enumerate() {
                let actual = runner::probe::block_bytes(p, r, cards).unwrap();
                if actual > max_here {
                    overflows.push(format!(
                        "{label} rank {r}: fit({max_here}) succeeded, but block_bytes={actual} (+{} bytes / {:.1} MiB over room)",
                        actual - max_here,
                        (actual - max_here) as f64 / (1024.0 * 1024.0),
                    ));
                    break;
                }
            }
        }
    }

    assert!(
        overflows.is_empty(),
        "DeepSeek::fit accepted resident staged plans whose runner block_bytes exceed room:\n{}",
        overflows.join("\n")
    );
}

/// Full 8-card EXL3 8-row single-chat copy round (with `CrewEight`): verifies `Front` 256 B
/// mailboxes, `Multi` buffers, `recorded()` (66 shapes for 4 chats = 64 single + 2 multi),
/// `model::check_room` on V100 and 32,290 MiB, `shape`/`blank`/`letter`/`said`, and full
/// `part.steps(&shape)` + `Plan::audit` including all 20 layers of `CrewEight` per board.
#[test]
fn eight_card_exl3_wide_copy_layout_recorded_letter_said_and_audit() {
    use crate::family::{Front, Memory};
    use crate::share::{Experts, HostFiles, Job};
    use crate::sight::Eyes;
    use desk::{Draw, Order, Round};
    use model::{Letter, Part, Step};
    use pack::{Rank, deepseek::{DEFAULT_YP, Image, Stage}};
    use std::sync::Arc;
    use units::{ChatNo, PieceNo, Pos, RoundNo, Rows, SlotNo, Word};

    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let obj = root.at("config").object().unwrap();
    let sizes = crate::Sizes::read(obj).unwrap();
    let host = Arc::new(HostFiles::new(obj.clone()));

    let slots = 4u8;
    let cap = 524_288u32;
    let mut parts = Vec::with_capacity(8);
    for r in 0..8 {
        let rank = Rank::new(r, 8).unwrap();
        let stage = Stage::of(rank).unwrap();
        let image = Image::with_exl3(&sizes, rank, exl3_specs_for(stage, 180, 120_000_000)).unwrap();
        let front = Front::of(&image);
        assert!(front.table.is_some());
        let m = Memory::new(&image, DEFAULT_YP, cap, slots, None, false);
        parts.push(crate::Share::new(m, slots, &host, Eyes::None, Experts::Resident));
    }

    // Recorded rounds: 4 slots x 2 parities x 8 widths + 2 multi-chat = 66 shapes; recorded()[0] stays 6-row.
    for part in &parts {
        let rec = part.recorded();
        assert_eq!(rec.len(), 66);
        assert_eq!(rec[0].run.as_ref().unwrap().rows, 6);
        assert_eq!(rec.iter().filter(|s| s.wide_single()).count(), 16);
    }

    // Mapped block + unified recorded-graph reserve fits both standard V100 and Stranger (32,290 MiB).
    model::check_room(&parts, 33_775_157_248).unwrap();
    model::check_room(&parts, 32_290u64 << 20).unwrap();

    // Build an 8-row single-chat copy order and check shape, blank, letter (Board 1), and said.
    let piece = PieceNo(41);
    let order = Order::Write {
        piece,
        rounds: vec![Round {
            chat: ChatNo(1),
            slot: SlotNo(0),
            no: RoundNo(5),
            from: Pos(64),
            rows: Rows(8),
            draw: Draw::Greedy,
            words: (100..108).map(Word).collect(),
            parents: vec![],
            pages: Default::default(),
            scores: vec![],
            beside_prompt: false,
            copies_on: true,
        }],
    };
    for (rank, part) in parts.iter_mut().enumerate() {
        let shape = part.shape(&order);
        assert!(shape.wide_single());
        assert!(shape.chats.is_empty());
        assert_eq!(shape.receipt, Some(crate::family::Mailbox::Round(piece.0 as usize % 2)));
        let mut room = vec![0u8; part.plan().letter as usize];
        let mut blank_letter = Letter::new(&mut room);
        part.blank(&shape, &mut blank_letter);
        if rank >= 4 {
            let mut room = vec![0u8; part.plan().letter as usize];
            let mut letter = Letter::new(&mut room);
            assert_eq!(part.letter(&order, &mut letter), shape);
        }
    }

    // Verify Share::said decoding on 8-card EXL3 (full 8w, 7w, seam break-off, early break-off, leak refusal).
    let (lo, hi) = (piece.0 as i32, (piece.0 >> 32) as i32);
    let pack_report = |targets: &[u32], draft0: Option<u32>| -> Vec<u8> {
        let mut f = [-1i32; 14];
        f[0] = lo;
        f[1] = hi;
        f[2] = targets.len() as i32;
        for (i, &w) in targets.iter().enumerate() {
            f[3 + i] = w as i32;
        }
        if let Some(d) = draft0 {
            f[9] = d as i32;
        }
        f.into_iter().flat_map(i32::to_le_bytes).collect()
    };
    let full = [pack_report(&[101, 102, 103, 104, 105, 106], Some(901)), pack_report(&[107, 108], None)].concat();
    let got = parts[0].said(&order, &full).unwrap();
    assert_eq!(got[0].words, (101..109).map(Word).collect::<Vec<_>>());
    assert_eq!(got[0].drafts.words, vec![Word(901)]);

    let seam = [pack_report(&[101, 102, 103, 104, 105, 777], Some(903)), pack_report(&[], None)].concat();
    let got = parts[0].said(&order, &seam).unwrap();
    assert_eq!(got[0].words, vec![Word(101), Word(102), Word(103), Word(104), Word(105), Word(777)]);

    let early = [pack_report(&[101, 777], Some(905)), pack_report(&[], None)].concat();
    let got = parts[0].said(&order, &early).unwrap();
    assert_eq!(got[0].words, vec![Word(101), Word(777)]);

    let leak = [pack_report(&[101, 777], Some(905)), pack_report(&[107], None)].concat();
    assert!(parts[0].said(&order, &leak).is_err());

    // Audit the full 8-row single-chat round on all eight ranks, CrewEight included.
    for (rank, part) in parts.iter().enumerate() {
        let shape = part.shape(&order);
        let r = shape.run.as_ref().unwrap();
        assert_eq!(r.job, Job::Write);
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap_or_else(|e| panic!("rank {rank} 8-card EXL3 wide-copy audit failed: {e}"));
        let count = |want: &str| steps.iter().filter(|s| matches!(s, Step::Run(l) if l.name() == want)).count();
        assert_eq!(count("experts_crew_eight"), 20, "rank {rank}");
        assert_eq!(count("experts_eight_moe"), 0, "rank {rank}");
        assert_eq!(count("links_stage"), 1, "rank {rank}");
        assert_eq!(count("links_receipt_multi"), 1, "rank {rank}");
        if rank < 4 {
            assert_eq!(count("state_engram_rows8"), 2, "rank {rank}");
            assert_eq!(count("state_engram_gate8"), 2, "rank {rank}");
        } else {
            assert_eq!(count("links_eight_settle_tap"), 3, "rank {rank}");
            assert_eq!(count("draft_spark_confirm_wide"), 1, "rank {rank}");
            assert_eq!(count("draft_spark_context"), 1, "rank {rank}");
            assert_eq!(count("draft_spark_chain_four"), 1, "rank {rank}");
        }
    }
}
