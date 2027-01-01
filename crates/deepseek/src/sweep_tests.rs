// SPDX-License-Identifier: Apache-2.0
//! The real two-stage desk, with the publisher's preamble from tests/copy.rs.
use crate::Policy;
use desk::*;
use model::{Family, Part, Wishes};
use runner::pipeline::Pipeline;

pub(super) fn ask(rows: usize, most: u32) -> Ask {
    let text = [2581, 270, 9637, 294, 270, 3702, 4106, 14, 295, 13966, 304, 1179];
    let prompt = text.into_iter().cycle().take(rows).map(Word).collect();
    let question = Question {
        prompt,
        most: Rows(most),
        ends: [].into(),
        draw: Draw::Greedy,
        more: None,
    };
    Ask {
        question,
        every_row: false,
        alone: false,
    }
}

fn desk(slots: u8) -> Desk<Policy> {
    desk_for(8, slots)
}

pub(super) fn desk_for(cards: usize, slots: u8) -> Desk<Policy> {
    let policy = Policy::with_pass_for(cards, Rows(32736), true).unwrap();
    Desk::new(
        policy,
        Settings {
            slots,
            longest: Pos(524288),
            company_us: 60_000_000,
        },
    )
}

pub(super) fn next(d: &mut Desk<Policy>) -> Order {
    let Some(Command::Pass(order)) = d.next_pipeline(Time(1)) else {
        panic!("read stopped")
    };
    order
}

pub(super) fn accept(d: &mut Desk<Policy>, o: &Order) -> Vec<Got> {
    let replies = o
        .answers()
        .iter()
        .map(|_| Said {
            words: vec![Word(2581)],
            logs: None,
            drafts: Drafts::default(),
        })
        .collect();
    d.done(o.piece(), replies)
}

#[test]
fn count_once_after_the_last_board_reports() {
    // Two full pieces, then 2560 rows with the prompt's last 512 behind them. Each of 20 layers asks
    // three questions and runs one expert group. Then the second board takes the end, a layer at a time.
    let mut d = desk(1);
    let q = ask(11256, 1);
    let chat = d.arrive(q.clone(), Time(0)).unwrap();
    let mut pipeline = Pipeline::new(2).unwrap();
    for step in 0..80 {
        let order = next(&mut d);
        let Order::Part { work, out: None, .. } = &order else {
            panic!("expected a staged group")
        };
        pipeline.advance(work).unwrap();
        let first = work[0].as_ref().unwrap();
        assert_eq!((first.first, first.end, first.of), (step, step + 1, 80));
        assert_eq!(
            (first.chunk.chat, first.chunk.from, first.chunk.rows),
            (chat, Pos(0), Rows(11256))
        );
        assert_eq!((first.chunk.depth, first.chunk.save), (Depth::Alone { from: 20 }, Some(Save::Prompt)));
        assert!(!order.is_short());
        assert!(accept(&mut d, &order).is_empty());
        assert_eq!(d.look(&q.question).to_read, 11256);
    }
    for layer in 0..20 {
        let order = next(&mut d);
        let Order::Part { work, out, .. } = &order else {
            panic!("missing group hand-off")
        };
        pipeline.advance(work).unwrap();
        assert!(work[0].is_none());
        let last = work[1].as_ref().unwrap();
        assert_eq!((last.first, last.end, last.of), (layer, layer + 1, 20));
        assert_eq!(*out, (layer == 19).then_some(last.chunk.no));
        assert_eq!(d.look(&q.question).to_read, 11256);
        let words = accept(&mut d, &order);
        assert_eq!(words.iter().map(|g| g.chat).collect::<Vec<_>>(), if layer == 19 { vec![chat] } else { vec![] });
    }
    assert!(pipeline.empty() && d.is_idle());
}

#[test]
fn a_departure_holds_the_slot_through_the_last_receipt() {
    let mut d = desk(1);
    let first = d.arrive(ask(11256, 1), Time(0)).unwrap();
    let start = next(&mut d);
    assert!(d.leave(first));
    accept(&mut d, &start);
    assert!(!d.is_idle());
    let second = d.arrive(ask(11256, 1), Time(1)).unwrap();
    let mut line = Pipeline::new(2).unwrap();
    let Order::Part { work, .. } = &start else {
        panic!("expected a part")
    };
    line.advance(work).unwrap();
    // 80 parts on the first board, then 20 on the second.
    for index in 1..=99 {
        let order = next(&mut d);
        let Order::Part { work, out, .. } = &order else {
            panic!("a group must drain")
        };
        line.advance(work).unwrap();
        assert!(work.iter().flatten().all(|w| w.chunk.chat == first));
        assert_eq!(out.is_some(), index == 99);
        if index == 99 {
            assert!(d.next_pipeline(Time(1)).is_none(), "slot still on the last board");
        }
        assert!(accept(&mut d, &order).is_empty());
    }
    assert!(line.empty());
    // The first chat's prompt was read to its end and kept. 11,256 less the word before the next, rounded
    // down to 16 and one block back: 11,232.
    let Order::Read { chunks, .. } = next(&mut d) else {
        panic!("second admission")
    };
    let [Chunk::Read(p)] = &chunks[..] else { panic!("one chunk") };
    assert_eq!((p.chat, p.from, p.rows), (second, Pos(11232), Rows(24)));
    assert!(matches!(p.start, Some(Start::Slot { at: Pos(11232), .. })));
}

#[test]
fn two_readers_keep_their_own_rows_then_resume_from_the_saved_ending() {
    let mut d = desk(2);
    let a = d.arrive(ask(11256, 1), Time(0)).unwrap();
    let b = d.arrive(ask(15348, 1), Time(0)).unwrap();
    let mut line = Pipeline::new(2).unwrap();
    let mut starts = vec![];
    let mut saves = vec![];
    let mut answers = vec![];
    while !d.is_idle() {
        let order = next(&mut d);
        if let Order::Part { work, out, .. } = &order {
            line.advance(work).unwrap();
            if let Some(w) = &work[0]
                && w.first == 0
                && w.chunk.from == Pos(0)
            {
                starts.push((w.chunk.chat, w.chunk.slot, w.chunk.rows));
            }
            if let Some(w) = &work[1]
                && Some(w.chunk.no) == *out
                && w.chunk.save == Some(Save::Prompt)
            {
                saves.push((w.chunk.chat, w.chunk.from, w.chunk.rows));
            }
        }
        answers.extend(accept(&mut d, &order).into_iter().map(|g| g.chat));
    }
    assert!(line.empty());
    assert_eq!(starts, [(a, SlotNo(0), Rows(11256)), (b, SlotNo(1), Rows(15348))]);
    assert_eq!(saves, [(a, Pos(0), Rows(11256)), (b, Pos(0), Rows(15348))]);
    assert_eq!(answers, [a, b]);
    // 15,348 rounded down to 16, then back one block = 15,328.
    d.arrive(ask(15364, 1), Time(1)).unwrap();
    let Order::Part { work, .. } = next(&mut d) else {
        panic!("resume after company")
    };
    let p = &work[0].as_ref().unwrap().chunk;
    assert_eq!((p.slot, p.from, p.rows), (SlotNo(1), Pos(15328), Rows(36)));
    assert!(matches!(p.start, Some(Start::Slot { at: Pos(15328), .. })));
}

#[test]
fn both_boards_restore_a_saved_prompt_before_a_grouped_suffix() {
    use model::{Letter, Step, numbers};
    let mut fit = fit(8);
    let mut d = Desk::new(fit.batching, fit.settings);
    // Writing 300 words displaces the live 256-row window. The saved
    // prompt ends at 15,348, so resume one 16-row block before 15,344.
    d.arrive(ask(15348, 300), Time(0)).unwrap();
    while !d.is_idle() {
        let order = next(&mut d);
        accept(&mut d, &order);
    }
    // A suffix of 8,380 has 8,380 - 512 - 4,092 = 3,776 rows between the first piece and the end. The end
    // is a piece of its own: with it they would be 4,288.
    let chat = d.arrive(ask(15328 + 8380, 1), Time(1)).unwrap();
    let start = next(&mut d);
    let Order::Part { work, .. } = &start else { panic!("missing resumed group") };
    let p = &work[0].as_ref().unwrap().chunk;
    assert_eq!((p.chat, p.from, p.rows), (chat, Pos(15328), Rows(8380)));
    assert_eq!(p.start, Some(Start::Slot { at: Pos(15328), from_copy: true }));
    // The handoff follows three attention parts and one product per layer.
    accept(&mut d, &start);
    for _ in 1..80 {
        let order = next(&mut d);
        accept(&mut d, &order);
    }
    let hand = next(&mut d);
    let Order::Part { work, .. } = &hand else { panic!("missing handoff") };
    assert_eq!(work[1].as_ref().unwrap().chunk.no, p.no);
    exchanges(&fit.parts);
    for (rank, part) in fit.parts.iter_mut().enumerate() {
        let order = if rank < 4 { &start } else { &hand };
        let mut room = vec![0; part.plan().letter as usize];
        let mut letter = Letter::new(&mut room);
        let shape = part.letter(order, &mut letter);
        let slot = &part.m.slots[0];
        assert_eq!(letter.copies(), &[(slot.history, slot.saved)], "rank {rank}");
        let first = part.steps(&shape).into_iter().find_map(|step| match step {
            Step::Copy { to, from } if to == part.m.meta => Some(from),
            _ => None,
        }).unwrap();
        let parts = letter.parts().to_vec();
        let told = |spot: model::Spot| {
            let (area, begin) = parts.iter().find(|(s, _)| s.at <= spot.at && spot.end() <= s.end()).unwrap();
            let at = begin + (spot.at - area.at) as usize;
            numbers(&room[at..at + spot.bytes as usize]).collect::<Vec<_>>()
        };
        let chunk = p.no.0 as i32;
        let piece = order.piece().0 as i32;
        let end = [1, 23196, chunk, 0, piece, 0, 0, 512];
        assert_eq!(told(model::Spot { bytes: 96, ..first }), [
            [1, 15328, chunk, 0, piece, 0, 0, 4092],
            [1, 19420, chunk, 0, piece, 0, 0, 3776],
            end,
        ].concat(), "rank {rank}");
        if rank >= 4 {
            // Only the end has a pass here, so only it is told which words it reads.
            assert_eq!(told(part.m.meta), end);
            let words: Vec<_> = p.words[23196..].iter().map(|w| w.0 as i32).collect();
            assert_eq!((words.len(), told(part.m.ids.part(0, 2048))), (512, words));
        }
    }
}

#[test]
fn a_writer_gets_a_turn_between_parts() {
    let mut d = desk(2);
    let writer = d.arrive(ask(12, 200), Time(0)).unwrap();
    let first = next(&mut d);
    assert_eq!(accept(&mut d, &first)[0].chat, writer);
    d.arrive(ask(11256, 1), Time(1)).unwrap();
    for at in 12..=111 {
        let w = next(&mut d);
        let Order::Write { rounds, .. } = &w else {
            panic!("writer owed a round")
        };
        assert_eq!(
            (rounds[0].chat, rounds[0].from, rounds[0].rows),
            (writer, Pos(at), Rows(1))
        );
        accept(&mut d, &w);
        let part = next(&mut d);
        let Order::Part { work, .. } = &part else {
            panic!("expected a part")
        };
        assert!(work.iter().flatten().any(|w| w.chunk.rows == Rows(11256)));
        accept(&mut d, &part);
    }
}

fn family() -> crate::DeepSeek {
    family_for(8)
}

pub(super) fn family_for(cards: usize) -> crate::DeepSeek {
    let json = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let config = json.at("config").object().unwrap();
    let sizes = crate::Sizes::read(config).unwrap();
    let heads: Vec<_> = (0..cards)
        .map(|index| {
            crate::Image::with_planes(&sizes, pack::Rank::new(index, cards).unwrap())
                .unwrap()
                .reserved_head(config.clone(), include_str!("../tests/index.sha256").trim())
                .unwrap()
        })
        .collect();
    crate::DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap()
}

fn fit(width: u32) -> model::Fit<crate::Share, Policy> {
    fit_at(width, 33_775_157_248)
}

/// A letter says what the processor's work costs, and that stands in each board's exchange, 84 MiB behind the one before.
fn exchanges(parts: &[crate::Share]) {
    for keeper in &parts.last().unwrap().keepers {
        let words: Vec<_> = (0..crate::processor::service::BYTES as usize / 4).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
        keeper.bind(words.leak()).unwrap();
    }
}

fn fit_at(width: u32, bytes: u64) -> model::Fit<crate::Share, Policy> {
    let wishes = Wishes {
        chats: Some(1),
        pass: Some(Rows(width * 4092)),
        ..Wishes::default()
    };
    family().fit(bytes, &wishes).unwrap()
}

#[test]
fn each_layer_routes_every_piece_before_any_expert_runs() {
    // With 26 GB a layer misses more than half of its experts, with all of a card fewer than a hundred.
    check_walk(fit_at(8, 26_000_000_000));
    check_walk(fit(8));
}

/// The processor computes whole experts. Each card leaves out those that its own table says are nowhere on the cards,
/// so a table that differed from its neighbour's would count a quarter twice, or not at all.
#[test]
fn the_four_cards_of_a_board_begin_with_the_same_table() {
    for paired in [false, true] {
        for chats in 1..=4 {
            let wishes = Wishes { chats: Some(chats), ..Wishes::default() };
            let fit = family().using_paired(paired).fit(33_775_157_248, &wishes).unwrap();
            let tables = |part: &crate::Share| part.m.plan.fixed.iter().filter(|(_, bytes)| bytes.len() == 384 * 4).map(|(_, bytes)| bytes.clone()).collect::<Vec<_>>();
            for (stage, board) in fit.parts.chunks(4).enumerate() {
                let first = tables(&board[0]);
                // Twenty owners on either board. When paired reads are enabled, P also has the eleven
                // independent maps of layers 9..19 during a lone long read.
                assert_eq!(first.len(), [20, if paired { 31 } else { 20 }][stage]);
                for (card, part) in board.iter().enumerate() {
                    let local = tables(part);
                    assert_eq!(local.len(), first.len());
                    for (layer, (a, b)) in first.iter().zip(local).enumerate() {
                        let held = |t: &[u8]| t.as_chunks::<4>().0.iter().filter(|w| i32::from_le_bytes(**w) >= 0).count();
                        assert!(*a == b, "paired={paired} {chats} chats, layer {layer} of a board: card 0 holds {}, card {card} holds {}", held(a), held(&b));
                    }
                }
            }
        }
    }
}

#[path = "sweep/layer_tests.rs"]
mod layer_tests;

#[test]
fn a_pack_with_a_picture_tower_still_groups_plain_text() {
    let wishes = Wishes { chats: Some(1), pass: Some(Rows(32736)), ..Wishes::default() };
    let fit = family().planning_pictures().fit(33_775_157_248, &wishes).unwrap();
    assert_eq!(fit.batching.tower(), Some(crate::tower::TURNS));
    check_walk(fit);
}

/// What the first twenty layers of a group do, one layer after the other: `parts` are the orders of one of them, `rows` its pieces.
pub(super) struct Layer {
    pub choices: Vec<(usize, i32)>,
    pub products: Vec<(usize, i32)>,
    pub tables: Vec<(usize, i32)>,
    pub single: Vec<(usize, i32)>,
    /// The parts in which experts were chosen, and for which layer.
    pub chosen: Vec<(usize, i32)>,
    /// The parts in which they were sent for: whose, which planes, and whether they wait until the main queue is through with their places.
    pub brought: Vec<(usize, i32, i32, bool)>,
    /// The parts that compute what all pieces ask for.
    pub sweeps: Vec<usize>,
    pub owners: Vec<(i32, model::Spot)>,
    pub writes: Vec<(i32, model::Spot)>,
    pub saves: Vec<(usize, model::Spot)>,
}

impl Layer {
    pub fn of(part: &crate::Share, parts: &[Order], layer: usize, rows: &[i32]) -> Self {
        use model::{Launch, Step};
        let mut l = Layer {
            choices: vec![], products: vec![], tables: vec![], single: vec![], chosen: vec![], brought: vec![], sweeps: vec![],
            owners: vec![], writes: vec![], saves: vec![],
        };
        let n = rows.iter().sum::<i32>();
        let at = |k: usize| rows[..k].iter().sum::<i32>();
        // Whose experts a list names.
        let mut lists = std::collections::HashMap::new();
        for (j, order) in parts.iter().enumerate() {
            for step in part.steps(&part.shape(order)) {
                match step {
                    Step::Run(Launch::ExpertsBankChoose(d)) => {
                        assert_eq!(d.rows, n);
                        if rows.len() > 3 {
                            // Nearly every expert is asked for: all that are absent, before anybody knows.
                            assert_eq!((d.piece, d.first, d.routed, d.quota), (0, 0, 0, 384));
                        } else {
                            // It counts the routes of the pieces before this one: those of the last of them are new. 24 beside the attention of 4,092 rows.
                            assert_eq!((d.piece as usize, d.first, d.routed, l.choices.len()), (j, at(j.saturating_sub(1)), at(j), j));
                            assert_eq!(d.quota, (24 * rows[j]).unsigned_abs().div_ceil(4092) as i32);
                        }
                        lists.insert(d.arrivals, d.layer);
                        l.chosen.push((j, d.layer));
                    }
                    Step::Run(Launch::ExpertsBankBring(d)) => l.brought.push((j, lists[&d.arrivals], d.half, d.behind == 1)),
                    Step::Run(Launch::ExpertsBankRest(d)) => {
                        assert_eq!((d.layer, d.rows, d.first), (layer as i32, n, if rows.len() > 3 { 0 } else { at(rows.len() - 1) }));
                        lists.insert(d.arrivals, d.layer);
                        l.sweeps.push(j);
                    }
                    Step::Run(Launch::ExpertsPrefetchRead(d)) => l.single.push((j, d.rows)),
                    Step::Run(Launch::StateFlashReadFold(d)) => l.owners.push((d.rows, d.wide)),
                    Step::Run(Launch::StateFlashReadWrite(d)) => l.writes.push((d.rows, d.wide)),
                    Step::Run(Launch::ExpertsFlashChoose(d)) => l.choices.push((j, d.rows)),
                    Step::Run(Launch::ExpertsFlashJoinPost(d)) => {
                        assert_eq!(rows.len(), 1);
                        l.products.push((j, d.rows));
                    }
                    Step::Run(Launch::ExpertsSweepPost(d)) => {
                        assert!(rows.len() > 1);
                        l.products.push((j, d.rows));
                    }
                    Step::Run(Launch::StateFlashReadRows(d)) => l.tables.push((j, d.rows)),
                    // On this board the end sees the rows before it.
                    Step::Run(Launch::AttentionLatentPromptRead(d)) => assert!(d.ring.is_some()),
                    Step::Copy { from, to } if to == part.m.slots[0].saved => l.saves.push((j, from)),
                    _ => (),
                }
            }
        }
        l
    }

    /// The same for every board that begins a prompt.
    pub fn check(&self, part: &crate::Share, layer: usize, rows: &[i32]) {
        let width = rows.len();
        let expected = rows.iter().copied().enumerate().collect::<Vec<_>>();
        assert_eq!(self.choices, expected);
        // A piece alone fetches what it asks for, as every read of that length does. Of more, what a layer misses comes once for all: of two or
        // three pieces some with each piece's attention, of more all of the next layer's while this one's products run. The rest comes at the end.
        const UP: i32 = 0;
        const DOWN: i32 = 1;
        const BOTH: i32 = 2;
        let own = layer as i32;
        let (mut chosen, mut brought) = (vec![], vec![]);
        if (2..=3).contains(&width) {
            chosen.extend((0..width).map(|k| (k, own)));
            brought.extend((0..width).map(|k| (k, own, BOTH, false)));
        } else if width > 3 && layer == 0 {
            chosen.push((0, 0));
            brought.extend([(0, 0, UP, false), (0, 0, DOWN, false)]);
        }
        if width > 1 {
            brought.push((width, own, BOTH, false));
        }
        if width > 3 && layer < 19 {
            chosen.push((width - 1, own + 1));
            brought.extend([(width, own + 1, UP, true), (width, own + 1, DOWN, true)]);
        }
        assert_eq!((&self.chosen, &self.brought), (&chosen, &brought));
        let (single, sweeps) = if width == 1 { (vec![(1, rows[0])], vec![]) } else { (vec![], vec![width]) };
        assert_eq!((&self.single, &self.sweeps), (&single, &sweeps));
        let rank = part.m.rank.index() % 4;
        assert_eq!(self.owners.len(), width);
        for (k, &(count, wide)) in self.owners.iter().enumerate() {
            // 4 * 560 + 1 or 3 rows: three ranks own 561. 3780 = 4 * 945. Of 514 rows three ranks own 129.
            assert_eq!(
                count,
                match rows[k] {
                    4092 => 1023,
                    2241 => [561, 561, 561, 558][rank],
                    2243 => [561, 561, 561, 560][rank],
                    3780 => 945,
                    514 => [129, 129, 129, 127][rank],
                    512 => 128,
                    other => panic!("a piece of {other}"),
                }
            );
            assert!(!wide.meets(part.m.read.wide), "a group spilled into ordinary streams");
            assert!(self.owners[..k].iter().all(|(_, earlier)| !wide.meets(*earlier)));
        }
        assert_eq!(self.writes, self.owners);
        assert_eq!(self.products, rows.iter().map(|&r| (width, r)).collect::<Vec<_>>());
        if matches!(layer, 1 | 14) {
            assert_eq!(self.tables, expected);
        } else {
            assert!(self.tables.is_empty());
        }
    }
}

/// A prompt of so many packets of keys: the packets, with the end behind them, and the pieces of the board that begins.
pub(super) fn pieces(full: usize) -> (Vec<i32>, Vec<i32>) {
    // Up to its end a prompt is cut at multiples of four. The end need not be one: a rank then
    // passes on the missing edge rows. Behind 1728 rows the end finds room in the same piece, behind 3780 it does not.
    let end = 512 + full as i32 % 4;
    let together = full % 2 == 1;
    let short = if together { 1728 } else { 3780 };
    let packets = [vec![4092; full - 1], vec![short, end]].concat();
    let rows = [vec![4092; full - 1], if together { vec![short + end] } else { vec![short, end] }].concat();
    assert_eq!(rows.len(), if together { full } else { full + 1 });
    (packets, rows)
}

fn check_walk(fit: model::Fit<crate::Share, Policy>) {
    use model::{Launch, Step};
    for full in 1..=8 {
        let (packets, rows) = pieces(full);
        let (end, width) = (packets[full], rows.len());
        let n = rows.iter().sum::<i32>() as usize;
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        desk.arrive(ask(n, 1), Time(0)).unwrap();
        let mut orders = vec![];
        let mut pipeline = Pipeline::new(2).unwrap();
        while !desk.is_idle() {
            let order = next(&mut desk);
            if let Order::Part { work, .. } = &order {
                pipeline.advance(work).unwrap();
            }
            accept(&mut desk, &order);
            orders.push(order);
        }
        assert!(pipeline.empty());
        assert_eq!(orders.len(), 20 * (width + 1) + 20);
        assert_eq!(crate::strangers::packets(&fit.parts, &orders), 4 * (full + 1));
        // Of all but the end only layer 20's keys cross. The wire cuts the bytes of the
        // end's rows in quarters, however many there are. Each receiver gathers all four.
        let hand = &orders[20 * (width + 1)];
        for (rank, part) in fit.parts.iter().enumerate() {
            let mut sent = 0;
            for step in part.steps(&part.shape(hand)) {
                let Step::Run(Launch::LinksStage(link)) = &step else { continue };
                let (_, fields) = crate::strangers::touches(&step);
                assert_eq!(link.rows, packets[sent]);
                if sent < full {
                    assert_eq!((link.wide, link.pre, link.blocks), (None, None, None));
                    let cache = if rank < 4 {
                        part.m.read.wide.part(0, 524288 * 356)
                    } else {
                        part.m.slots[0].cache[&20]
                    };
                    assert_eq!(link.mirror, Some(cache));
                    assert!(!cache.meets(link.checks));
                    sent += 1;
                    continue;
                }
                assert_eq!((link.mirror, link.blocks), (None, None));
                let rows = end as u64;
                for (field, start, bytes) in [("wide", link.wide.unwrap(), rows * 81920), ("pre", link.pre.unwrap(), rows * 16)] {
                    let expected = if rank < 4 {
                        (doors::Use::In, start.part(rank as u64 * (bytes / 4), bytes / 4))
                    } else {
                        (doors::Use::Out, start.part(0, bytes))
                    };
                    let &(how, _, spot) = fields.iter().find(|(_, name, _)| *name == field).unwrap();
                    assert_eq!((how, spot), expected, "rank {rank}, packet {sent}, {field}");
                }
                sent += 1;
            }
            assert_eq!(sent, full + 1);
        }
        for part in &fit.parts[..4] {
            for layer in 0..20 {
                let begin = layer * (width + 1);
                let found = Layer::of(part, &orders[begin..=begin + width], layer, &rows);
                found.check(part, layer, &rows);
                // The next question can go on from here once every layer has the prompt's last rows.
                assert_eq!(found.saves, if layer == 19 { vec![(width, part.m.slots[0].history)] } else { vec![] });
            }
        }
    }
}

/// 970 rows are one piece on the first board, and their last 514 the second one's. There the processor can take
/// the experts that few rows ask for. The first card of each board hands it the rows and adds what comes back.
#[test]
fn both_boards_share_the_missing_experts_of_a_short_prompt_with_the_processor() {
    use model::{Launch, Step};
    let wishes = Wishes { chats: Some(1), pass: Some(Rows(32736)), ..Wishes::default() };
    let fit = family().using_processor(true).fit(33_775_157_248, &wishes).unwrap();
    let asks = |n: usize| {
        let mut d = Desk::new(fit.batching.clone(), fit.settings);
        d.arrive(ask(n, 1), Time(0)).unwrap();
        let mut orders = vec![];
        while !d.is_idle() {
            let order = next(&mut d);
            accept(&mut d, &order);
            orders.push(order);
        }
        let of = |part: &crate::Share| -> Vec<(char, i32, i32)> {
            let steps = orders.iter().flat_map(|order| part.steps(&part.shape(order)));
            steps.filter_map(|step| match step {
                Step::Run(Launch::ExpertsSplitRead(d)) => Some(('c', -1, d.rows)),
                Step::Run(Launch::ExpertsHostPost(d)) => Some(('p', d.layer, d.rows)),
                Step::Run(Launch::ExpertsPrefetchRead(d)) => {
                    assert!(d.selected.is_some());
                    Some(('r', -1, d.rows))
                }
                Step::Run(Launch::ExpertsHostSum(d)) => Some(('s', -1, d.rows)),
                _ => None,
            }).collect()
        };
        fit.parts.iter().map(of).collect::<Vec<_>>()
    };
    // Layer i of the last 20 leaves 256 + 127 * (38 - i) rows to those behind it: 510 at layer 36. That is eight stripes of 64.
    let deep = [vec![514; 16], vec![512, 384, 256, 128]].concat();
    let split = |layers: Vec<(i32, i32)>, first: bool| -> Vec<(char, i32, i32)> {
        let all = |(i, n)| if first { vec![('c', -1, n), ('p', i, n), ('r', -1, n), ('s', -1, n)] } else { vec![('c', -1, n), ('r', -1, n)] };
        layers.into_iter().flat_map(all).collect()
    };
    let found = asks(970);
    for (rank, one) in found.iter().enumerate() {
        let layers = if rank < 4 { (0..20).map(|i| (i, 970)).collect() } else { (20..40).zip(deep.clone()).collect() };
        assert_eq!(*one, split(layers, rank % 4 == 0), "rank {rank}");
    }
    // Two pieces use the bank on the first board. Only the second board uses these single-piece calls.
    let found = asks(5066);
    for (rank, one) in found.iter().enumerate() {
        let layers = if rank < 4 { vec![] } else { (20..40).zip(deep.clone()).collect() };
        assert_eq!(*one, split(layers, rank % 4 == 0), "rank {rank}");
    }
}

/// Of a prompt's streams: which of their bytes lies where on the four cards of a board.
#[derive(Clone, Default, PartialEq, Debug)]
pub(super) struct Lies(std::collections::BTreeMap<(usize, u64), (u64, u64)>);

impl Lies {
    /// The bytes from `at` on, as (distance from `at`, how many, first byte of the stream).
    pub fn at(&self, card: usize, at: u64, bytes: u64) -> Vec<(u64, u64, u64)> {
        let end = at + bytes;
        let near = self.0.range((card, 0)..(card, end)).filter(|&(_, &(e, _))| e > at);
        near.map(|(&(_, a), &(e, first))| (a.max(at) - at, e.min(end) - a.max(at), first + (a.max(at) - a))).collect()
    }

    fn clear(&mut self, card: usize, at: u64, bytes: u64) {
        let end = at + bytes;
        let near: Vec<_> = self.0.range((card, 0)..(card, end)).filter(|&(_, &(e, _))| e > at).map(|(&(_, a), &(e, first))| (a, e, first)).collect();
        for (a, e, first) in near {
            self.0.remove(&(card, a));
            if a < at { self.0.insert((card, a), (at, first)); }
            if e > end { self.0.insert((card, end), (e, first + (end - a))); }
        }
    }

    fn put(&mut self, card: usize, at: u64, what: &[(u64, u64, u64)]) {
        for &(far, bytes, first) in what {
            self.0.insert((card, at + far), (at + far + bytes, first));
        }
    }
}

/// The scalars of a prompt's streams are told apart from the wide rows by this.
const PRE: u64 = 1 << 40;

impl Lies {
    /// What layer 19 leaves on the four cards: each has a quarter of the last piece's rows, rounded up. `last`: the two parts of that piece.
    pub fn behind_the_group(parts: &[crate::Share], last: [&Order; 2], n: u64) -> Self {
        use doors::{On, Use};
        let mut lies = Self::default();
        let first = (n.div_ceil(4092) - 1) * 4092;
        let quarter = (n - first).div_ceil(4);
        for (card, part) in parts.iter().enumerate() {
            let steps = last.map(|order| part.steps(&part.shape(order))).concat();
            let place = |field: &str| steps.iter().rev().find_map(|step| {
                let (door, all) = crate::strangers::touches(step);
                let last = door.starts_with("flash_read") || door.starts_with("state_flash_read");
                all.into_iter().find(|(how, name, _)| last && *name == field && *how == Use::InOut).map(|(_, _, spot)| spot)
            });
            let at = quarter * card as u64;
            let mine = quarter.min(n - first - at);
            for (field, width, stream) in [("wide", 81920, 0), ("pre", 16, PRE)] {
                let spot = place(field).unwrap();
                assert_eq!((spot.on, spot.bytes), (On::Here, mine * width), "{field}");
                lies.put(card, spot.at, &[(0, spot.bytes, stream + (first + at) * width)]);
            }
        }
        lies
    }

    /// Whether a place holds this stream from this row on, without a gap. What lies there side by side can have come in pieces.
    pub fn holds(&self, card: usize, spot: model::Spot, field: &str, row: u64) -> bool {
        let first = if field == "pre" { PRE + row * 16 } else { row * 81920 };
        let mut next = 0;
        for (far, bytes, byte) in self.at(card, spot.at, spot.bytes) {
            if (far, byte) != (next, first + next) {
                return false;
            }
            next += bytes;
        }
        next == spot.bytes
    }

    /// Carries out every copy of one order between the four cards. Between two meetings nobody waits for anybody, so the cards take their turns in both
    /// orders, and the same has to come out. `look` sees each step before it.
    pub fn after(&self, parts: &[crate::Share], order: &Order, mut look: impl FnMut(usize, &model::Step, &Lies)) -> Self {
        use doors::{On, Use};
        use model::{Launch, Step};
        let steps: Vec<_> = parts.iter().map(|part| part.steps(&part.shape(order))).collect();
        let meets = |step: &Step| matches!(step, Step::Run(Launch::AttentionLatentPromptMeet(_)));
        let lists: Vec<Vec<&[Step]>> = steps.iter().map(|all| all.split_inclusive(meets).collect()).collect();
        assert!(lists.iter().all(|one| one.len() == lists[0].len()));
        // What each card does up to one meeting.
        let sections: Vec<Vec<&[Step]>> = (0..lists[0].len()).map(|k| lists.iter().map(|one| one[k]).collect()).collect();
        let [one, other] = [[0, 1, 2, 3], [3, 2, 1, 0]].map(|turns| {
            let mut now = self.clone();
            for section in &sections {
                for card in turns {
                    for step in section[card] {
                        look(card, step, &now);
                        let place = |spot: &model::Spot| match spot.on {
                            On::Here => Some(card),
                            On::Peer(p) => Some(p as usize),
                            On::Host => None,
                        };
                        if let Step::Copy { from, to } = step {
                            let what = place(from).map_or(vec![], |c| now.at(c, from.at, from.bytes));
                            if let Some(c) = place(to) {
                                now.clear(c, to.at, to.bytes);
                                now.put(c, to.at, &what);
                            }
                            continue;
                        }
                        for (how, _, spot) in crate::strangers::touches(step).1 {
                            if how != Use::In && let Some(c) = place(&spot) {
                                now.clear(c, spot.at, spot.bytes);
                            }
                        }
                    }
                }
            }
            now
        });
        assert_eq!(one, other, "two cards touch the same bytes between two meetings");
        one
    }
}

/// The four cards share the rows of a piece, the wire takes a quarter of the end's bytes from each.
#[test]
fn an_end_that_shares_its_piece_crosses_whole() {
    use model::{Launch, Step};
    let fit = fit(8);
    // One piece with an end of 512 to 515, a piece that is full to the last row, and a second piece.
    for n in [768u64, 2241, 2242, 2243, 4092, 6695, 8181] {
        let mut d = Desk::new(fit.batching.clone(), fit.settings);
        d.arrive(ask(n as usize, 1), Time(0)).unwrap();
        let mut orders = vec![];
        while !d.is_idle() {
            let order = next(&mut d);
            accept(&mut d, &order);
            orders.push(order);
        }
        let hand = 20 * (n.div_ceil(4092) as usize + 1);
        assert_eq!(orders.len(), hand + 20);
        let end = 512 + n % 4;
        let mut sent = 0;
        let begin = Lies::behind_the_group(&fit.parts[..4], [&orders[hand - 2], &orders[hand - 1]], n);
        begin.after(&fit.parts[..4], &orders[hand], |card, step, now| {
            if !matches!(step, Step::Run(Launch::LinksStage(l)) if l.wide.is_some()) {
                return;
            }
            let (_, all) = crate::strangers::touches(step);
            for (field, width) in [("wide", 81920), ("pre", 16)] {
                let (_, _, spot) = all.iter().find(|(_, name, _)| *name == field).unwrap();
                // The end's bytes are cut in four, wherever that is in a row.
                let part = end * width / 4;
                assert_eq!(spot.bytes, part);
                let byte = if field == "pre" { PRE } else { 0 } + (n - end) * width + card as u64 * part;
                let mut next = 0;
                for (far, bytes, first) in now.at(card, spot.at, spot.bytes) {
                    assert_eq!((far, first), (next, byte + next), "{n} rows, card {card}, {field}");
                    next += bytes;
                }
                assert_eq!(next, part, "{n} rows, card {card}, {field}");
            }
            sent += 1;
        });
        assert_eq!(sent, 2 * 4, "both orders of the cards");
    }
}

#[test]
fn the_end_goes_through_the_second_board_by_itself() {
    use model::{Launch, Step};
    let fit = fit(8);
    // Layer i of the last 20 leaves 256 + 127 * (38 - i) rows to those behind it: 510 at layer 36,
    // then 383, 256 and one. The passes are whole stripes of 64, two at least, and one row more where the end has one over.
    for (n, expected) in [
        (8132, [vec![512; 17], vec![384, 256, 128]].concat()),
        (8141, [vec![513; 17], vec![385, 257, 129]].concat()),
        (8139, [vec![515; 16], vec![512, 384, 256, 128]].concat()),
    ] {
        let mut d = Desk::new(fit.batching.clone(), fit.settings);
        d.arrive(ask(n, 1), Time(0)).unwrap();
        let mut orders = vec![];
        while !d.is_idle() {
            let order = next(&mut d);
            accept(&mut d, &order);
            orders.push(order);
        }
        // A full piece, and one with the end behind it: 20 layers of two questions and one product.
        assert_eq!(orders.len(), 80);
        for part in &fit.parts[4..] {
            let mut routes = vec![];
            let mut saves = 0;
            for (k, order) in orders[60..].iter().enumerate() {
                for step in part.steps(&part.shape(order)) {
                    match step {
                        Step::Run(Launch::ExpertsFlashChoose(d)) => routes.push(d.rows),
                        Step::Run(Launch::AttentionLatentPromptRead(d)) => assert_eq!(d.ring, None),
                        Step::Copy { to, .. } if to == part.m.slots[0].saved => {
                            assert_eq!(k, 19);
                            saves += 1;
                        }
                        _ => (),
                    }
                }
            }
            assert_eq!((routes, saves), (expected.clone(), 1));
        }
    }
}

#[test]
fn a_group_is_cut_into_as_few_pieces_as_hold_it() {
    use crate::read::sweep::Cuts;
    let edges = [4092, 4095, 4096, 4604, 4607, 4608, 8184, 8187, 8188, 8696, 8700, 32736, 32740, 33248, 33251];
    for n in (768..=33251).step_by(7).chain(edges) {
        let cuts = Cuts::new(n, true);
        let pieces: Vec<_> = (0..cuts.count()).map(|k| cuts.piece(k)).collect();
        let packets: Vec<_> = (0..cuts.packets()).map(|k| cuts.packet(k)).collect();
        for spans in [&pieces, &packets] {
            assert_eq!((spans[0].start, spans.last().unwrap().end), (0, n));
            assert!(spans.windows(2).all(|two| two[0].end == two[1].start));
            assert!(spans.iter().all(|s| (1..=4092).contains(&s.len())), "{n}: {spans:?}");
            assert!(spans.iter().all(|s| s.start % 4 == 0));
        }
        assert_eq!(pieces.len(), n.div_ceil(4092), "{n}");
        // The end crosses by itself, and no piece of the first board divides it.
        let end = n - (512 + n % 4);
        assert_eq!(packets.last().unwrap().start, end);
        assert!(pieces.last().unwrap().start <= end, "{n}");
        assert_eq!(packets[..packets.len() - 1].iter().map(|s| s.start).collect::<Vec<_>>(), (0..end).step_by(4092).collect::<Vec<_>>());
    }
    // Of a group that others follow every row crosses as keys.
    for n in [28644, 32736] {
        let cuts = Cuts::new(n, false);
        assert_eq!((cuts.count(), cuts.packets()), (n / 4092, n / 4092));
        assert!((0..cuts.count()).all(|k| cuts.piece(k) == cuts.packet(k) && cuts.piece(k) == (4092 * k..4092 * (k + 1))));
    }
}

#[test]
fn a_round_behind_a_grouped_prompt_finds_the_words_before_it() {
    use model::Letter;
    let mut fit = fit(8);
    let mut d = Desk::new(fit.batching, fit.settings);
    let q = ask(8141, 1);
    d.arrive(q.clone(), Time(0)).unwrap();
    let order = next(&mut d);
    exchanges(&fit.parts);
    let part = &mut fit.parts[0];
    let mut room = vec![0; part.plan().letter as usize];
    part.letter(&order, &mut Letter::new(&mut room));
    // The first word written stands at 8,141. Its table row hangs on the words at 8,138 to 8,140.
    let w = &q.question.prompt;
    assert_eq!(part.before(0, 8141), [w[8138], w[8139], w[8140]]);
}

#[test]
fn the_physical_cuts_and_the_end() {
    for cards in [4, 8] {
        check_cuts(cards);
    }
    // Twelve cards hold all experts and keep the cuts that their answers were judged with.
    assert!(Policy::with_pass_for(12, Rows(8184), false).is_err());
}

fn check_cuts(cards: usize) {
    let policy = Policy::with_pass_for(cards, Rows(32736), true).unwrap();
    let cuts = |end, every_row| {
        let mut d = desk_for(cards, 1);
        let mut a = ask(end, 1);
        a.every_row = every_row;
        d.arrive(a, Time(0)).unwrap();
        let mut result = vec![];
        while !d.is_idle() {
            let order = next(&mut d);
            let first = crate::share::prompt(&order, 0);
            if let Some((p, 0, ..)) = first {
                assert_eq!(p.from.0, result.iter().sum::<u32>());
                result.push(p.rows.0);
            }
            accept(&mut d, &order);
        }
        result
    };
    // A short question is one chunk. From 768 rows on the last 512 to 515 go alone.
    assert_eq!(cuts(767, false), [767]);
    assert_eq!(cuts(768, false), [768]);
    assert_eq!(cuts(6695, false), [6695]);
    assert_eq!(cuts(32000, false), [32000]);
    // 54,411 - 515 = 13 * 4,092 + 700: fourteen pieces in two groups of seven.
    assert_eq!(cuts(54411, false), [28644, 25767]);
    // 128,000 - 512 = 31 * 4,092 + 636: four groups of eight.
    assert_eq!(cuts(128000, false), [32736, 32736, 32736, 29792]);
    // Nine pieces go as five and four.
    assert_eq!(cuts(9 * 4092 + 512, false), [20460, 16880]);
    assert_eq!(cuts(2 * 4092 + 3072, true), [4092, 4092, 1024, 1024, 1024]);
    assert_eq!(policy.sizes().chunk, Rows(4092));
    for pass in [0, 4093, 4092 * 9] {
        assert!(Policy::with_pass_for(cards, Rows(pass), true).is_err());
    }
}

#[test]
fn the_next_group_starts_in_the_order_that_sends_the_previous_one() {
    use model::{Launch, Letter, Step, numbers};
    let mut fit = fit(8);
    let mut d = Desk::new(fit.batching, fit.settings);
    d.arrive(ask(9 * 4092 + 512, 1), Time(0)).unwrap();
    let mut orders = vec![];
    while !d.is_idle() {
        let order = next(&mut d);
        accept(&mut d, &order);
        orders.push(order);
    }
    assert_eq!(crate::strangers::packets(&fit.parts, &orders), 4 * (9 + 1));
    // 5 pieces, 1 expert part, 20 layers. The next 4 begin at 20,460.
    let order = &orders[120];
    let Order::Part { work, .. } = order else {
        panic!("expected two live groups")
    };
    assert_eq!(work[0].as_ref().unwrap().chunk.from, Pos(20460));
    assert_eq!(work[1].as_ref().unwrap().chunk.from, Pos(0));
    exchanges(&fit.parts);
    for (rank, part) in fit.parts.iter_mut().enumerate() {
        let mut room = vec![0; part.plan().letter as usize];
        let mut letter = Letter::new(&mut room);
        let s = part.letter(order, &mut letter);
        let posted = letter.parts().to_vec();
        let mut at = vec![];
        for step in part.steps(&s) {
            match step {
                Step::Copy { to, from } if to == part.m.meta => {
                    if let Some((slot, start)) = posted
                        .iter()
                        .find(|(spot, _)| spot.at <= from.at && spot.end() >= from.end())
                    {
                        let begin = *start + (from.at - slot.at) as usize;
                        let header = numbers(&room[begin..begin + 32]).collect::<Vec<_>>();
                        at.push((header[1], header[7]));
                    }
                }
                Step::Run(Launch::LinksStage(link)) => {
                    assert_eq!((link.send, link.rows), (i32::from(rank < 4), 4092));
                }
                _ => (),
            }
        }
        let mut expected = vec![(0, 4092), (4092, 4092), (8184, 4092), (12276, 4092), (16368, 4092)];
        if rank < 4 {
            expected.push((20460, 4092));
        }
        assert_eq!(at, expected);
    }
}

#[test]
fn a_million_places_of_keys_cross_before_the_end() {
    use model::{Launch, Step};
    let fit = family()
        .fit(33_775_157_248, &Wishes {
            longest: Some(Pos(1_048_576)), chats: Some(1), pass: Some(Rows(32736)), ..Wishes::default()
        })
        .unwrap();
    // Seven full pieces, and a short one with the end: nine parts a layer on the first board.
    let mut d = Desk::new(fit.batching.clone(), fit.settings);
    d.arrive(ask(7 * 4092 + 64 + 512, 1), Time(0)).unwrap();
    for _ in 0..180 {
        let o = next(&mut d);
        accept(&mut d, &o);
    }
    let hand = next(&mut d);
    for (rank, part) in fit.parts.iter().enumerate() {
        let mut packets = vec![];
        let mut compressed = 0;
        for step in part.steps(&part.shape(&hand)) {
            match step {
                Step::Run(Launch::LinksStage(p)) => packets.push((p.rows, p.mirror.map(|area| area.bytes), p.wide.is_some() && p.pre.is_some())),
                Step::Run(Launch::AttentionLatentAppend(_)) => compressed += 1,
                _ => (),
            }
        }
        let keys = Some(356 * 1_048_576);
        assert_eq!(packets, [vec![(4092, keys, false); 7], vec![(64, keys, false), (512, None, true)]].concat());
        // The first board makes the keys of all but the end, whose own the second one makes.
        assert_eq!(compressed, if rank < 4 { 8 } else { 1 });
    }
}

#[test]
fn short_contexts_pay_only_for_groups_they_can_use() {
    let family = family();
    // One place stays for the answer. 768 rows are 256 and the end, 4,604 are 4,092 and the end, and 4,608 make two pieces.
    for (cap, full) in [(768, 0), (769, 1), (4605, 1), (4609, 2), (8000, 2), (32000, 8), (36000, 8)] {
        let wishes = Wishes {
            chats: Some(1),
            longest: Some(Pos(cap)),
            pass: Some(Rows(32736)),
            ..Wishes::default()
        };
        let fit = family.fit(33_775_157_248, &wishes).unwrap();
        assert_eq!(fit.parts[0].m.streams.as_ref().map_or(0, |s| s.capacity()), full);
        assert!(fit.parts[4].m.streams.is_none());
    }
}

#[test]
fn both_engram_tables_are_asked_for_one_part_early() {
    use crate::Table;
    use crate::read::sweep::Turn;
    let fit = fit(8);
    let mut d = Desk::new(fit.batching, fit.settings);
    d.arrive(ask(31488, 1), Time(0)).unwrap();
    let mut ahead = vec![];
    for k in 0..180 {
        let order = next(&mut d);
        let turn = Turn::of(&fit.parts[0].m, &order);
        if let Some(of) = turn.coming(&order) {
            ahead.push((k, of.table, of.from, of.rows));
            let (p, ..) = crate::share::prompt(&order, 0).unwrap();
            assert!(std::sync::Arc::ptr_eq(&p.words, &of.words));
        }
        accept(&mut d, &order);
    }
    // 31,488 rows are seven full pieces and 2,844 with the end. With
    // nine parts a layer, parts 8 and 125 precede layers 1 and 14.
    let mut expected = vec![];
    for (start, table) in [(8, Table::BeforeOne), (125, Table::BeforeFourteen)] {
        for i in 0..7 {
            expected.push((start + i, table, 4092 * i, 4092));
        }
        expected.push((start + 7, table, 28644, 2844));
    }
    assert_eq!(ahead, expected);
}

#[test]
fn every_layer_takes_its_missing_experts_from_the_same_bank() {
    check_products(false);
}

#[test]
fn leaving_during_the_first_product_cannot_abandon_a_group() {
    check_products(true);
}

fn check_products(leave: bool) {
    use model::{Launch, Step};
    let fit = fit(8);
    let mut d = Desk::new(fit.batching, fit.settings);
    let chat = d.arrive(ask(31488, 1), Time(0)).unwrap();
    type Calls = (doors::experts::BankRest, doors::experts::BankGate, doors::experts::BankDown);
    let mut previous: [Vec<Calls>; 4] = [const { vec![] }; 4];
    for layer in 0..20 {
        for _ in 0..8 {
            let attention = next(&mut d);
            accept(&mut d, &attention);
        }
        let group = next(&mut d);
        // A departure must still drain the entire layer through layer 19.
        if leave && layer == 0 {
            assert!(d.leave(chat));
        }
        for (part, prior) in fit.parts[..4].iter().zip(&mut previous) {
            let steps = part.steps(&part.shape(&group));
            let one = |found: Vec<Launch>| {
                assert_eq!(found.len(), 1);
                found[0]
            };
            let calls = |wanted: fn(&Launch) -> bool| -> Vec<Launch> {
                steps.iter().filter_map(|s| if let Step::Run(l) = s && wanted(l) { Some(*l) } else { None }).collect()
            };
            let Launch::ExpertsBankRest(rest) = one(calls(|l| matches!(l, Launch::ExpertsBankRest(_)))) else { unreachable!() };
            let Launch::ExpertsBankDown(down) = one(calls(|l| matches!(l, Launch::ExpertsBankDown(_)))) else { unreachable!() };
            let gates = calls(|l| matches!(l, Launch::ExpertsBankGate(_)));
            let [Launch::ExpertsBankGate(first), Launch::ExpertsBankGate(late)] = gates[..] else { panic!("{} first products", gates.len()) };
            assert_eq!((first.late, late), (0, doors::experts::BankGate { late: 1, ..first }));
            // Seven full pieces and 2,844 rows share one ID array. Full grouped fit adds Borrow::prefix
            // (20.attn 1,976,832 + 20.six.compress 5,507,584 = 7,484,416 B) and Space::new(8) (1,093,980,704 B),
            // with unified `model::graph_bytes(12)` = 128 MiB + 12 * 3.2 MiB (fixed = 3,089,528,576 B):
            // 33,775,157,248 - 3,089,528,576 - 7,484,416 - 1,093,980,704 - 80,128 - 61,696 = 29,584,021,728 B,
            // floor(29,584,021,728 / 4,538,368) = 6,518 quarters; bank width = ceil((7,680 - 6,518) / 19) = 62,
            // leaving 6,518 - 62 = 6,456 resident places (384 - floor(6,456 / 20) = 62 misses).
            assert_eq!(rest.width, 62);
            assert_eq!((rest.layer, rest.rows, rest.first), (layer, 31488, 0));
            assert_eq!([rest.ids.bytes, down.gains.bytes], [31488 * 24; 2]);
            assert_eq!(first.hidden.bytes, 31488 * 10240);
            assert_eq!(rest.order.bytes, 31488 * 6 * 4);
            assert_eq!(first.mid.bytes, 31488 * 6 * 576 * 2);
            assert_eq!(down.band.bytes, 31488 * 6 * 256 * 2);
            // One hands to the next what it has made.
            assert_eq!((rest.plan, rest.order), (first.plan, first.order));
            assert_eq!((first.plan, first.order, first.mid, first.hidden), (down.plan, down.order, down.mid, down.hidden));
            assert!([(first.pool, first.cache), (down.pool, down.cache)].iter().all(|two| *two == (first.pool, first.cache)));
            let scratch = [first.hidden, first.mid, down.band, first.order, first.plan];
            for (i, spot) in scratch.iter().enumerate() {
                assert!(scratch[..i].iter().all(|other| !spot.meets(*other)));
            }
            assert_eq!(first.pool.bytes, 62 * 4_538_368);
            // Those are the last places. Before them lie some where no expert is while a prompt is read, and some of these are the bank's.
            let own = first.cache.from(first.cache.bytes - 6456 * 4_538_368);
            assert!([rest.places, rest.history, own].iter().all(|own| !own.meets(rest.table) && !own.meets(first.pool)));
            // One bank for all layers, and two directories of it by turns.
            if let [.., (before, gate, _)] = prior[..] {
                assert_eq!((gate.pool, gate.cache), (first.pool, first.cache));
                assert!(!before.table.meets(rest.table) && !before.places.meets(rest.places) && !before.history.meets(rest.history));
            }
            if let [.., (before, ..), _] = prior[..] {
                assert_eq!(before.table, rest.table);
            }
            prior.push((rest, first, down));
            let mut copies = vec![];
            let mut posts = vec![];
            let mut started = false;
            for s in steps {
                match s {
                    Step::Copy { to, from } if to.meets(first.hidden) => {
                        assert!(!started && !from.meets(first.hidden));
                        assert_eq!(to.bytes, from.bytes);
                        copies.push(to);
                    }
                    Step::Run(Launch::ExpertsBankRest(_)) => started = true,
                    Step::Run(Launch::ExpertsSweepPost(p)) => {
                        assert!(started);
                        assert_eq!(p.routed.bytes, p.rows as u64 * 10240);
                        posts.push(p.routed);
                    }
                    _ => (),
                }
            }
            let mut at = 0;
            let wanted = [4092, 4092, 4092, 4092, 4092, 4092, 4092, 2844].map(|n| {
                let piece = first.hidden.part(at, n * 10240);
                at = piece.end() - first.hidden.at;
                piece
            });
            assert_eq!(copies, wanted);
            assert_eq!(posts, wanted);
        }
        accept(&mut d, &group);
    }
    if leave {
        for layer in 0..20 {
            let landing = next(&mut d);
            let Order::Part { work, out, .. } = &landing else { panic!("missing hand-off") };
            let p = &work[1].as_ref().unwrap().chunk;
            assert_eq!((p.chat, p.rows, *out), (chat, Rows(31488), (layer == 19).then_some(p.no)));
            assert!(accept(&mut d, &landing).is_empty());
        }
        d.settle(Time(1));
        assert!(d.is_idle());
    }
}

#[test]
fn short_groups_share_one_request_per_layer() {
    use crate::read::Traffic;
    use crate::read::sweep::{Phase, Turn};
    use model::{Launch, Step};
    let wishes = Wishes { chats: Some(1), pass: Some(Rows(32736)), ..Wishes::default() };
    for (cards, enabled) in [(8, true), (8, false), (4, true), (4, false)] {
        let fit = family_for(cards).using_processor(enabled).fit(33_775_157_248, &wishes).unwrap();
        for (rows, pieces) in [(5066, 2), (8184, 2), (8192, 3), (12276, 3), (12288, 4)] {
            let mut d = Desk::new(fit.batching.clone(), fit.settings);
            d.arrive(ask(rows, 1), Time(0)).unwrap();
            for layer in 0..20 {
                for _ in 0..pieces {
                    let order = next(&mut d);
                    accept(&mut d, &order);
                }
                let order = next(&mut d);
                for (rank, part) in fit.parts[..4].iter().enumerate() {
                    let shape = part.shape(&order);
                    assert!(matches!(Turn::of(&part.m, &order), Turn::First { phase: Phase::Experts { layer: i }, .. } if i == layer));
                    let split = enabled && pieces <= 3;
                    assert_eq!(shape.traffic != Traffic::Cards, split, "rows {rows}, layer {layer}");
                    let mut calls = vec![];
                    let mut selected = None;
                    let mut sent = None;
                    let mut added = 0;
                    for step in part.steps(&shape) {
                        let Step::Run(launch) = step else { continue };
                        match launch {
                            Launch::ExpertsSplitSweep(a) => {
                                assert_eq!((a.layer as usize, a.rows as usize), (layer, rows));
                                selected = Some(a.selected);
                                calls.push("choose");
                            }
                            Launch::ExpertsSweepSend(a) => {
                                assert_eq!(Some(a.selected), selected);
                                assert_eq!(a.rows as usize, rows);
                                sent = Some(a);
                                calls.push("send");
                            }
                            Launch::AttentionLatentPromptMeet(_) if !calls.contains(&"product") => calls.push("meet"),
                            Launch::ExpertsBankRest(a) => {
                                assert_eq!(a.selected, selected.map(|flags| flags.part(0, 384 * 4)));
                                calls.push("product");
                            }
                            Launch::ExpertsBankDown(a) => assert_eq!(a.selected, selected.map(|flags| flags.part(0, 384 * 4))),
                            Launch::ExpertsSweepSum(a) => {
                                let send = sent.unwrap();
                                assert_eq!((send.mail, send.selected), (a.mail, a.selected));
                                assert_eq!(a.offsets, send.offsets.part(added * 4, a.rows as u64 * 4));
                                assert_eq!(a.sum, part.m.result);
                                added += a.rows as u64;
                                calls.push("add");
                            }
                            Launch::ExpertsSweepPost(_) => calls.push("post"),
                            _ => (),
                        }
                    }
                    let mut expected = vec![];
                    if split {
                        expected.push("choose");
                        if rank == 0 {
                            expected.push("send");
                        }
                        expected.push("meet");
                    }
                    expected.push("product");
                    for _ in 0..pieces {
                        if split && rank == 0 {
                            expected.push("add");
                        }
                        expected.push("post");
                    }
                    assert_eq!(calls, expected);
                    assert_eq!(added, if split && rank == 0 { rows as u64 } else { 0 });
                }
                accept(&mut d, &order);
            }
        }
    }
}
