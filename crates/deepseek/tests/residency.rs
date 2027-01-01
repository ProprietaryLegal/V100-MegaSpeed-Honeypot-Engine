// SPDX-License-Identifier: Apache-2.0
//! A TP4 lane keeps its quarter across the cut at layer 20.
use deepseek::{Image, Sizes};
use pack::Rank;

// The files use bytes. In memory a column has eight words of scales or one.
const QUARTER: u64 = 1152 * (2560 + 8 * 8) + 5120 * (288 + 8);

#[test]
fn only_target_experts_leave_the_rank_files() {
    let source = json::parse(include_bytes!("1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    // Independent sums of the stripes that a real pack's head lists, each padded to 256 and a file to 2 MiB, without those of
    // the publisher's arrays that the fast round has in its own form.
    for (first, bytes) in [(0, 2_369_781_760usize), (4, 4_722_786_304)] {
        for lane in 0..4 {
            let rank = Rank::new(first + lane, 8).unwrap();
            let image = Image::with_planes(&sizes, rank).unwrap();
            assert_eq!(image.bytes(), bytes);
            assert!(image.planes() && image.banks.is_empty());
            for layer in 0..40 {
                assert_eq!(
                    image.spans.contains_key(&format!("{layer}.six.shared")),
                    (layer < 20) == (first == 0)
                );
                assert!(!image.spans.contains_key(&format!("{layer}.up")));
                assert!(!image.spans.contains_key(&format!("{layer}.down")));
            }
            assert!(
                image
                    .stripes
                    .iter()
                    .all(|s| !s.name.starts_with("layers.") || !s.name.contains(".ffn.experts."))
            );
            for layer in 40..43 {
                if first == 4 {
                    let bytes = |k| image.spans[&format!("{layer}.{k}")].len();
                    assert_eq!(bytes("up") + bytes("down"), 128 * 3 * 5120 * 576 * 17 / 32);
                } else {
                    assert!(!image.spans.contains_key(&format!("{layer}.up")));
                }
            }
            let mut head = image
                .reserved_head(config.clone(), include_str!("index.sha256").trim())
                .unwrap();
            image.verify(&head).unwrap();
            let tables = head
                .sizes
                .get("host_tables")
                .unwrap()
                .at("tables")
                .object()
                .unwrap();
            let host = tables
                .get("routed")
                .unwrap()
                .at("routed")
                .whole::<u64>()
                .unwrap();
            assert_eq!(host, 40 * 384 * 3 * 5120 * 2304 * 17 / 32);
            head.tensors[0].name = "head.weight".into();
            assert!(image.verify(&head).is_err());
        }
    }
}

/// Version 4 of this engine cut packs that also have the publisher's arrays. They stay good, with fewer experts on the cards.
#[test]
fn a_pack_with_both_forms_of_its_arrays_is_still_read() {
    let source = json::parse(include_bytes!("1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    let published = pack::deepseek::Choices::published();
    // As the heads of three such packs' ranks say.
    for (rank, cards, bytes) in [(0, 4, 9_743_368_192usize), (0, 8, 3_680_501_760), (4, 8, 7_386_169_344)] {
        let rank = Rank::new(rank, cards).unwrap();
        let mut head = Image::with_planes(&sizes, rank).unwrap().reserved_head(config.clone(), include_str!("index.sha256").trim()).unwrap();
        head.sizes.set("planes", 1);
        assert_eq!(Image::of_head(&sizes, &head, &published).unwrap().bytes(), bytes);
        head.sizes.set("planes", 3);
        assert!(Image::of_head(&sizes, &head, &published).unwrap_err().to_string().contains("form 3"));
    }
}

/// What a layer's part of the directory says at the start: each expert's place, or -1.
fn directory(plan: &model::Plan, places: model::Spot) -> Vec<i32> {
    let (_, bytes) = plan.fixed.iter().find(|(spot, _)| *spot == places).unwrap();
    assert_eq!(bytes.len(), 384 * 4);
    model::numbers(bytes).collect()
}

fn family(cards: usize) -> deepseek::DeepSeek {
    use model::Family;
    let source = json::parse(include_bytes!("1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    let heads = (0..cards)
        .map(|rank| {
            Image::with_planes(&sizes, Rank::new(rank, cards).unwrap())
                .unwrap()
                .reserved_head(config.clone(), include_str!("index.sha256").trim())
                .unwrap()
        })
        .collect::<Vec<_>>();
    deepseek::DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().using_processor(false)
}

#[test]
fn the_start_option_takes_the_processors_share_away_and_fails_where_there_is_none() {
    let shared = || family(8).using_processor(true);
    let alone = family(8).host_bytes();
    assert_eq!(shared().with_processor(true).unwrap().host_bytes(), alone + 2 * (84 << 20));
    assert_eq!(shared().with_processor(false).unwrap().host_bytes(), alone);
    assert!(family(8).with_processor(true).is_err());
    assert!(family(12).using_processor(true).with_processor(true).is_err());
}

#[test]
fn single_piece_posts_before_fetch_and_adds_just_once() {
    use doors::Launch;
    use model::{Family, Part, Step, Wishes};
    let wishes = Wishes { chats: Some(1), ..Wishes::default() };
    for enabled in [false, true] {
        let fit = family(8).using_processor(enabled).fit(33_775_157_248, &wishes).unwrap();
        let mut clocks = [None; 2];
        for (rank, part) in fit.parts.iter().enumerate() {
            let leader = enabled && rank % 4 == 0;
            let mut pending = None;
            let mut split = None;
            let mut measures = Vec::new();
            let mut reads = 0;
            let mut replies = 0;
            for step in part.steps(&part.others()[0]) {
                match step {
                    Step::Run(Launch::ExpertsTimeRead(d)) => {
                        assert!(enabled && reads == 0);
                        assert_eq!(d.rank, (rank % 4) as i32);
                        measures.push(d.times);
                    }
                    Step::Run(Launch::ExpertsSplitRead(d)) => {
                        assert!(enabled && split.replace(d).is_none());
                        let together = model::Spot { at: d.links.end(), ..d.links };
                        assert_eq!(measures, [together, d.links]);
                        assert_eq!(d.processor.end(), d.links.at);
                        let words = (d.processor, d.links);
                        assert_eq!(*clocks[rank / 4].get_or_insert(words), words);
                    }
                    Step::Run(Launch::ExpertsHostPost(d)) => {
                        assert!(leader && pending.replace(d).is_none());
                        assert_eq!(d.mail.part(80, 16), split.unwrap().processor);
                        assert_eq!(d.layer as usize, (rank / 4) * 20 + reads);
                    }
                    Step::Run(Launch::ExpertsPrefetchRead(d)) => {
                        assert_eq!(pending.is_some(), leader);
                        assert_eq!(split.is_some(), enabled);
                        assert_eq!(d.selected, split.map(|s| s.selected));
                        if let Some(s) = split.take() {
                            assert_eq!((s.places, s.ids, s.rows), (d.places, d.ids, d.rows));
                            assert_eq!(s.selected.at, d.plan.end());
                        }
                        if let Some(post) = pending {
                            assert_eq!(Some(post.selected), d.selected);
                            assert_eq!((post.ids, post.hidden), (d.ids, d.hidden));
                        }
                        reads += 1;
                    }
                    Step::Run(Launch::ExpertsHostSum(d)) => {
                        let post = pending.take().unwrap();
                        assert_eq!(reads, replies + 1);
                        assert_eq!((d.mail, d.selected, d.ids, d.add), (post.mail, post.selected, post.ids, 1));
                        replies += 1;
                    }
                    Step::Run(Launch::ExpertsFlashJoin(_) | Launch::ExpertsFlashJoinPost(_)) => {
                        assert!(pending.is_none());
                    }
                    _ => (),
                }
            }
            assert!(pending.is_none() && split.is_none());
            assert_eq!(measures.len(), if enabled { 2 } else { 0 });
            assert_eq!(reads, 20);
            assert_eq!(replies, if leader { 20 } else { 0 });
        }
        if enabled {
            assert_ne!(clocks[0], clocks[1]);
        }
    }
}

#[test]
fn only_offloaded_boards_ask_for_expert_sums() {
    use doors::{Launch, On};
    use model::{Family, Part, Step, Wishes};
    let wishes = Wishes { chats: Some(1), ..Wishes::default() };
    for cards in [4, 8, 12] {
        let old = family(cards).host_bytes();
        let family = family(cards).using_processor(true);
        let tail = if cards == 12 { 0 } else { cards as u64 / 4 * (84 << 20) };
        assert_eq!(family.host_bytes(), old + tail);
        let fit = family.fit(33_775_157_248, &wishes).unwrap();
        for (rank, part) in fit.parts.iter().enumerate() {
            assert_eq!(part.host_exchange(), if rank + 1 == cards { tail } else { 0 });
            let mut layers = Vec::new();
            let mut reads = Vec::new();
            let mut asks = None;
            for step in part.steps(&part.recorded()[0]) {
                match step {
                    Step::Run(Launch::ExpertsHostSix(d)) => {
                        assert!(cards != 12 && asks.is_none());
                        // The board's exchange is all four cards': each one's rows and sums go by its own quarter of the columns.
                        assert_eq!((d.rank as usize, d.mail.on, d.mail.bytes), (rank % 4, On::Host, 84 << 20));
                        let experts = fit.parts[cards - 1].host_range().unwrap();
                        assert_eq!(d.mail.at, experts.end + rank as u64 / 4 * (84 << 20));
                        layers.push((d.places, d.cache));
                        asks = Some((d.layer, d.mail, d.turn, d.asked, d.sums));
                    }
                    // The step right behind it takes the answer to the same question.
                    Step::Run(Launch::LinksHostSettle(d)) => {
                        assert_eq!(asks.take(), Some((d.layer, d.reply, d.turn, d.asked, d.sums)));
                        assert_eq!(d.rank as usize, rank % 4);
                    }
                    Step::Run(Launch::LinksHostSettleTap(d)) => {
                        assert_eq!(asks.take(), Some((d.layer, d.reply, d.turn, d.asked, d.sums)));
                        assert_eq!(d.rank as usize, rank % 4);
                    }
                    Step::Run(Launch::LinksSixSettle(_) | Launch::LinksSixSettleTap(_)) => assert!(asks.is_none(), "nobody takes the answer"),
                    Step::Run(Launch::ExpertsPlacedSix(_)) => panic!("no layer has all its experts here"),
                    Step::Run(Launch::ExpertsKeepSix(_)) => panic!("writes must never carry a quarter"),
                    _ => (),
                }
            }
            assert!(asks.is_none(), "nobody takes the last layer's answer");
            for step in part.steps(&part.others()[0]) {
                if let Step::Run(Launch::ExpertsPrefetchRead(d)) = step {
                    assert_eq!(d.rows, 7);
                    reads.push((d.places, d.cache));
                }
            }
            assert_eq!(layers.is_empty(), cards == 12);
            assert_eq!(layers, reads);
            if cards == 4 {
                assert_eq!(layers.len(), 40);
            }
        }
    }
}

#[test]
fn experts_in_host_memory_are_read_in_groups_unless_asked_otherwise() {
    use model::{Family, Part, Wishes};
    use units::Rows;
    let first_card = |cards, pass| {
        let wishes = Wishes { chats: Some(1), pass, ..Wishes::default() };
        family(cards).fit(33_775_157_248, &wishes).unwrap().parts[0].plan().fixed.clone()
    };
    for cards in [4, 8] {
        assert!(first_card(cards, None) == first_card(cards, Some(Rows(32736))), "{cards} cards");
        assert!(first_card(cards, None) != first_card(cards, Some(Rows(4092))), "{cards} cards");
    }
}

#[test]
fn two_stages_use_the_same_tp4_doors_and_one_host_copy() {
    use doors::{Launch, On};
    use model::{Family, Part, Step, Wishes};
    let family = family(8);
    // Read piece by piece. Groups, which eight cards form by themselves, leave the first board fewer places.
    let wishes = Wishes {
        chats: Some(1),
        pass: Some(units::Rows(4092)),
        ..Wishes::default()
    };
    let room = 33_775_157_248;
    let fit = family.fit(room, &wishes).unwrap();
    let each = 20 * 384 * QUARTER;
    // "check" reports these separately from the shared routed table:
    // 16 * 94,660,352 + 4 * 4 * 64 = 1,514,566,656 B rails+receipts, aligned to 4 KiB = 1,514,569,728 B,
    // plus 129,280 * 5,120 * 2 = 1,323,827,200 B words' table = 2,838,396,928 B,
    // rounded up to 2 MiB pages: ceil(2,838,396,928 / 2,097,152) = 1,354 pages = 2,839,543,808 B.
    let front = 1354 << 21;
    assert_eq!(family.host_bytes(), front);
    assert_eq!(fit.parts.len(), 8);
    let mut board = Vec::new();
    for (rank, p) in fit.parts.iter().enumerate() {
        let plan = p.plan();
        // The first real boot exhausted device memory before opening the
        // streams. Include a 64-bit address for each host page that this card sees, in 64 MiB units: none of another card's experts.
        let maps = ((front + each) / 4096 * 8).next_multiple_of(64 << 20);
        assert_eq!(maps, 128 << 20);
        assert!(plan.here + (256 << 20) + maps <= room);
        let mut used = vec![];
        let mut history = vec![];
        let steps = p.steps(&p.recorded()[0]);
        let mut transfers = 0;
        for step in steps {
            match step {
                Step::Run(Launch::ExpertsPlacedSix(d)) => {
                    assert_eq!(d.rows, 6);
                    assert_eq!(d.up.bytes, 384 * 1152 * 2560);
                    assert_eq!(d.up_scale.bytes, 384 * 1152 * 8 * 8);
                    assert_eq!(d.down.bytes, 384 * 5120 * 288);
                    assert_eq!(d.down_scale.bytes, 384 * 5120 * 8);
                    assert_eq!(d.cache.on, On::Here);
                    assert_eq!(d.cache.bytes, d.slots as u64 * QUARTER);
                    assert_eq!(d.places.bytes, 384 * 4);
                    used.push(d);
                }
                Step::Run(Launch::ExpertsKeepSix(d)) => {
                    let written = used.last().unwrap();
                    assert_eq!(written.carried, d.carried);
                    assert_eq!(d.carried.on, On::Here);
                    assert_eq!(d.carried.bytes, 36 * QUARTER);
                    assert_eq!((d.ids, d.rows), (written.ids, written.rows));
                    assert_eq!((d.cache, d.places), (written.cache, written.places));
                    assert_eq!(d.history.bytes, 384 * 4);
                    assert!(history.iter().all(|&(_, old)| old != d.history));
                    history.push((used.len() - 1, d.history));
                }
                Step::Run(Launch::LinksStage(d)) => {
                    assert_eq!(d.peer as usize, rank ^ 4);
                    assert!(d.mirror.is_none() && d.blocks.is_none());
                    transfers += 1;
                }
                _ => (),
            }
        }
        assert_eq!(transfers, 1);
        assert_eq!(used.len(), 20);
        // Public c1 fit split. Count the distinct hits in each 16-place
        // band over 34,849 turns and take the highest prices on this board.
        let expected = if rank < 4 {
            [368, 368, 368, 304, 368, 384, 336, 304, 296, 304, 320, 304, 368, 384, 304, 368, 272, 336, 336, 368]
        } else {
            [272, 288, 304, 352, 288, 256, 288, 320, 288, 320, 320, 352, 336, 327, 352, 352, 320, 352, 352, 336]
        };
        // From sizes at room = 33,775,157,248 and Pool::head(20) = 61,696, QUARTER = 4,538,368
        // with unified RAIL (94,660,352 B BANK) and `model::graph_bytes(12)` = 128 MiB + 12 * 3.2 MiB:
        // board 0 fixed = 3,091,623,680 -> floor(30,683,471,872 / 4,538,368) = 6,760;
        // board 1 fixed = 4,840,662,272 -> floor(28,934,433,280 / 4,538,368) = 6,375.
        let all = if rank < 4 { 6760 } else { 6375 };
        assert_eq!(expected.iter().sum::<i32>(), all);
        // A layer that has all its experts here counts nothing: it never misses one.
        let whole = |layer: usize| expected[layer] == 384;
        assert_eq!((0..20).filter(|&layer| whole(layer)).count(), if rank < 4 { 2 } else { 0 });
        assert!(history.iter().map(|&(layer, _)| layer).eq((0..20).filter(|&layer| !whole(layer))));
        // One pool for all layers. Each begins behind the places of the one before it.
        let mut directories = Vec::new();
        let mut taken = 0;
        for (d, slots) in used.iter().zip(expected) {
            assert_eq!((d.slots, d.cache), (all, used[0].cache));
            let ids = directory(plan, d.places);
            let assigned = ids.iter().copied().filter(|v| *v != -1).collect::<Vec<_>>();
            assert_eq!(assigned, (taken..taken + slots).collect::<Vec<_>>());
            taken += slots;
            directories.push(ids);
        }
        if rank.is_multiple_of(4) {
            board = directories;
        } else {
            assert_eq!(directories, board);
        }
        let start = front + rank as u64 * each;
        assert_eq!(p.host_range(), Some(if rank == 0 { 0 } else { start }..start + each));
        assert_eq!(p.host_alone(), Some(start..start + each), "no card has addresses for another's experts");
        let extent = plan
            .kept
            .iter()
            .filter(|s| s.on == On::Host)
            .map(|s| s.end())
            .max()
            .unwrap();
        assert_eq!(extent, front + 8 * each);
        let preload = p.begin();
        plan.audit(&preload).unwrap();
        let mut uploads = preload.iter().filter_map(|step| match step {
            Step::Copy { from, to } => Some((*from, *to)),
            _ => None,
        });
        for (i, d) in used.iter().enumerate() {
            let layer = start + i as u64 * (each / 20);
            assert_eq!((d.up.on, d.up.at), (On::Host, layer));
            // A place holds the four planes of its expert's quarter one behind the other.
            for (expert, &place) in board[i].iter().enumerate().filter(|(_, place)| **place >= 0) {
                let mut cursor = d.cache.at + place as u64 * QUARTER;
                for (source, size) in [(d.up, 1152 * 2560), (d.up_scale, 1152 * 8 * 8), (d.down, 5120 * 288), (d.down_scale, 5120 * 8)] {
                    let (from, to) = uploads.next().unwrap();
                    assert_eq!((to.on, to.at, to.bytes), (On::Here, cursor, size));
                    assert_eq!((from.on, from.at, from.bytes), (On::Host, source.at + expert as u64 * size, size));
                    cursor += size;
                }
            }
        }
        assert!(uploads.next().is_none());
        let steps = p.steps(&p.others()[0]);
        let [mut visited, mut here] = [0; 2];
        for step in steps {
            match step {
                Step::Run(Launch::ExpertsPrefetchRead(d)) => {
                    let (layer, counts) = history[visited];
                    let round = &used[layer];
                    assert_eq!(d.rows, 7);
                    assert_eq!((d.slots, d.cache, d.places), (round.slots, round.cache, round.places));
                    assert_eq!(d.history, counts);
                    assert_eq!((d.gate, d.gate_scale), (round.up, round.up_scale));
                    assert_eq!((d.down, d.down_scale), (round.down, round.down_scale));
                    visited += 1;
                }
                Step::Run(Launch::ExpertsPlacedRead(d)) => {
                    let layer = used.iter().position(|round| round.places == d.places).unwrap();
                    assert!(whole(layer), "a single piece fetched separately from its resident gates");
                    here += 1;
                }
                Step::Run(Launch::ExpertsKeep(_)) => {
                    panic!("a single piece fetched separately from its resident gates")
                }
                _ => {}
            }
        }
        assert_eq!((visited, here), (history.len(), 20 - history.len()));
    }
    let Err(error) = family.fit(4 << 30, &wishes) else {
        panic!("four GiB cannot hold the last stage")
    };
    assert!(
        error.contains("short") && error.contains("bytes"),
        "{error}"
    );
}

#[test]
fn the_first_four_ranks_look_at_pictures_in_both_cuts() {
    use desk::Model;
    use doors::Launch;
    use model::{Family, Part, Step, Wishes};

    let wishes = Wishes { chats: Some(1), ..Wishes::default() };
    for cards in [4, 8] {
        let fit = family(cards).planning_pictures().fit(33_775_157_248, &wishes).unwrap();
        assert!(fit.batching.tower().is_some());
        for (rank, part) in fit.parts.iter().enumerate() {
            // The startup list contains one complete picture and one
            // short pass with picture rows. Only the first twenty layers
            // use experts in that pass. Layer 20 supplies keys alone.
            let mut cells = 0;
            let mut over = 0;
            let mut routed = 0;
            for shape in part.others() {
                for step in part.steps(&shape) {
                    match step {
                        Step::Run(Launch::VisionFlashCells(_)) => cells += 1,
                        Step::Run(Launch::VisionFlashOver(_)) => over += 1,
                        Step::Run(Launch::ExpertsFlashChoose(d)) if d.kinds.is_some() => {
                            assert_eq!(d.picture_bias.unwrap().bytes, 384 * 4);
                            routed += 1;
                        }
                        _ => (),
                    }
                }
            }
            let expected = if rank < 4 { (1, 1, 20) } else { (0, 0, 0) };
            assert_eq!((cells, over, routed), expected, "rank {rank} of {cards}");
        }
    }
}

#[test]
fn single_board_keeps_both_engrams_and_has_no_stage_transfers() {
    use doors::{Launch, On};
    use model::{Family, Part, Step, Wishes};
    let family = family(4);
    // Read piece by piece. Groups leave the experts fewer places.
    let wishes = Wishes {
        chats: Some(1),
        pass: Some(units::Rows(4092)),
        ..Wishes::default()
    };
    let fit = family.fit(33_775_157_248, &wishes).unwrap();
    let each = 40 * 384 * QUARTER;
    // The table of 129,280 words, in BF16, lies there once for all cards, in 632 pages of 2 MiB. A card's own experts begin with such a page.
    let words = 129_280 * 5120 * 2;
    let front = 632 << 21;
    assert!(words <= front && front - words < 1 << 21 && each.is_multiple_of(1 << 21));
    assert_eq!(family.host_bytes(), front);
    assert_eq!(fit.parts.len(), 4);
    for (lane, part) in fit.parts.iter().enumerate() {
        let begin = front + each * lane as u64;
        assert_eq!(part.host_range(), Some(if lane == 0 { 0 } else { begin }..begin + each));
        assert_eq!(part.host_alone(), Some(begin..begin + each), "no card has addresses for another's experts");
        assert_eq!(part.host_homes().unwrap(), [(if lane == 0 { front } else { 0 }, vec![]), (each, vec![]), (0, vec![])]);
        // X and P share the one embedding. Round their unpadded combined size to 2 MiB.
        // 96 of the drafter's experts stay away, too: nobody asks for them.
        let away = part.away();
        assert_eq!((away.place(&(0..words)), away.bytes(), part.plan().weights.bytes), (0..0, words + 96 * 4_700_160, 5_767_168_000 - words - 96 * 4_700_160));
        // Runner::answer splits a non-staged reply at its last 16 bytes.
        // DeepSeek's decoder must receive all fourteen report words.
        let answer = part.plan().answer;
        assert_eq!(answer.bytes, 14 * 4 + 16);
        for shape in part.recorded().into_iter().chain(part.others()) {
            let ops = part.steps(&shape);
            let Some(Step::Copy { from, to }) = ops.last() else {
                panic!("missing local status on rank {lane}");
            };
            assert_eq!(*to, answer.part(56, 16));
            assert_eq!((from.on, from.at, from.bytes), (On::Here, 0, 16));
        }
        // 33,775,157,248 bytes less 6,311,729,408 fixed (including unified graph_bytes(12)) and 123,136 for directories and shares.
        // The public bands leave three places for layer 11 after the last complete band.
        let slots = [
            224, 208, 176, 160, 160, 144, 128, 128, 128, 128, 128, 131, 144, 176, 144, 176, 128, 160, 144, 208,
            128, 144, 144, 176, 128, 112, 128, 144, 128, 144, 144, 144, 144, 160, 160, 160, 144, 160, 160, 176,
        ];
        assert_eq!(slots.iter().sum::<i32>(), 6051);
        let resident = |places| directory(part.plan(), places).iter().filter(|place| **place >= 0).count() as i32;
        let mut ranges = vec![];
        for step in part.steps(&part.recorded()[0]) {
            match step {
                Step::Run(Launch::LinksStage(_) | Launch::LinksReceipt(_)) => {
                    panic!("unexpected stage traffic")
                }
                Step::Run(Launch::ExpertsPlacedSix(d)) => {
                    assert_eq!(d.up.on, On::Host);
                    assert_eq!((d.slots, resident(d.places)), (6051, slots[ranges.len()]));
                    ranges.push(d.up.at..d.down_scale.end());
                }
                _ => (),
            }
        }
        assert_eq!(ranges.len(), 40);
        for (n, range) in ranges.iter().enumerate() {
            let lo = begin + n as u64 * (each / 40);
            assert_eq!(*range, lo..lo + each / 40);
        }
        for shape in part.others() {
            assert!(part.steps(&shape).iter().all(|step| !matches!(
                step,
                Step::Run(Launch::LinksStage(_) | Launch::LinksReceipt(_))
            )));
        }
    }
}

#[test]
fn three_boards_keep_the_words_table_on_the_cards() {
    use doors::{Launch, On};
    use model::{Family, Part, Step, Wishes};
    use units::Pos;
    let family = family(12);
    // Twelve cards with planes: SHUTTLES (16 * 94,660,352 + 8 * 4 * 256 = 1,514,573,824, 256 B per multi-chat receipt mailbox)
    // + assist::HOST (24 * (1,023 * 10,240 + 256) = 251,418,624) = 1,765,992,448 B, no words' table.
    let bank = (64u64 + 4092 * 23133).next_multiple_of(256);
    let shuttles = 16 * bank + 8 * 4 * 256;
    let assist = 24 * (1023 * 10240 + 256);
    assert_eq!(family.host_bytes(), shuttles + assist);
    let fit = family.fit(33_775_157_248, &Wishes { chats: Some(1), longest: Some(Pos(4096)), ..Wishes::default() }).unwrap();
    for (rank, part) in fit.parts.iter().enumerate() {
        // Twelve-card fast packs leave target-layer raw byte scales in Away and pack them to 3.2-bit u64 words on load;
        // embed itself stays on the card (bytes 0..table_bytes are not away).
        let layers = [14u64, 14, 12][rank / 4];
        let raw_scales = layers * 384 * (1152 * 160 + 5120 * 18);
        assert_eq!(part.away().bytes(), raw_scales, "rank {rank}");
        if rank < 4 {
            let table_bytes = 129_280u64 * 5120 * 2;
            assert_eq!(part.away().place(&(0..table_bytes)), 0..table_bytes, "embed must not be in Away on board X");
        }
        assert_eq!(part.host_range(), None);
        assert_eq!(part.host_alone(), None);
        for step in part.steps(&part.recorded()[0]) {
            match step {
                Step::Run(Launch::StateSeed(d)) => {
                    assert_eq!(d.table.on, On::Here, "three boards keep embed on the card");
                }
                Step::Run(Launch::StateSeedStamp(d)) => {
                    assert_eq!(d.table.on, On::Here, "three boards keep embed on the card");
                }
                _ => (),
            }
            if let Step::Run(Launch::ExpertsSixMoe(d)) = step {
                assert_eq!(d.up_scale.bytes, 384 * 1152 * 8 * 8);
                assert_eq!(d.down_scale.bytes, 384 * 5120 * 8);
            }
        }
    }
}

#[test]
fn damaged_words_table_stops_host_fill_and_block_loader_while_skipping_card_copies() {
    use model::{Family, Part, Wishes};
    use pack::{BLOCK, BadBlock, Crc32c, Head, Layout, PAGE, Pack, Rank, STEP, Weight, aligned};
    use std::fs::{self, File, OpenOptions};
    use std::os::unix::fs::FileExt;
    use units::Pos;

    let words = 129_280 * 5120 * 2usize; // 1,323,827,200 B = 315 * 4 MiB + 2,621,440 B
    assert_eq!((words / BLOCK, words % BLOCK), (315, 2_621_440));
    let data_bytes = 316 * BLOCK; // 316 whole 4 MiB blocks: block 315 straddles the end of embed
    let crc = Crc32c::new().unwrap();
    let zero_crc = crc.checksum(&vec![0u8; BLOCK]);
    let mut b0 = vec![0u8; BLOCK];
    let mut b7 = vec![0u8; BLOCK];
    let mut b315 = vec![0u8; BLOCK];
    b0[0..8].copy_from_slice(b"WORDS000");
    b7[1234..1242].copy_from_slice(b"BLOCK007");
    b315[2_621_432..2_621_440].copy_from_slice(b"ENDTABLE");
    b315[2_621_440..2_621_448].copy_from_slice(b"ONCARD00");
    let mut sums = vec![zero_crc; 316];
    sums[0] = crc.checksum(&b0);
    sums[7] = crc.checksum(&b7);
    sums[315] = crc.checksum(&b315);

    let mut sizes = json::Object::default();
    sizes.set("n", 1);
    let head = Head {
        family: "deepseek_v41".into(),
        sizes,
        rank: Rank::new(0, 8).unwrap(),
        drafter: None,
        pictures: false,
        tokenizer: "tokenizer.json".into(),
        chat_form: "deepseek_v41".into(),
        fingerprint: "0".repeat(64),
        data_bytes,
        crc32c: sums,
        tensors: vec![
            Weight { name: "embed.weight".into(), layout: Layout::Native, shape: vec![words], offset: 0, bytes: words },
            Weight { name: "tail.weight".into(), layout: Layout::Native, shape: vec![data_bytes - words], offset: words, bytes: data_bytes - words },
        ],
    };
    let raw = head.json().to_string().into_bytes();
    let start = (raw.len() + 24).next_multiple_of(STEP);
    let dir = std::env::temp_dir().join(format!("honeypot-words-damaged-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rank0.hpk");
    let file = File::create(&path).unwrap();
    let mut prefix = [0u8; 24];
    prefix[..8].copy_from_slice(b"HONEYPK\0");
    prefix[8..12].copy_from_slice(&1u32.to_le_bytes());
    prefix[12..16].copy_from_slice(&(raw.len() as u32).to_le_bytes());
    prefix[16..20].copy_from_slice(&crc.checksum(&raw).to_le_bytes());
    file.write_all_at(&prefix, 0).unwrap();
    file.write_all_at(&raw, 24).unwrap();
    file.set_len((start + data_bytes) as u64).unwrap();
    file.write_all_at(&b0, start as u64).unwrap();
    file.write_all_at(&b7, (start + 7 * BLOCK) as u64).unwrap();
    file.write_all_at(&b315, (start + 315 * BLOCK) as u64).unwrap();
    drop(file);

    // Build an 8-card resident pack plan (no panels, standalone front) to exercise fill_host + away().
    let source = json::parse(include_bytes!("1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let fam = deepseek::DeepSeek::with_choices(config, 8, &pack::deepseek::Choices::mia()).unwrap();
    let mut fit = fam.fit(33_775_157_248, &Wishes { chats: Some(1), longest: Some(Pos(4096)), ..Wishes::default() }).unwrap();
    let part = &mut fit.parts[0];
    let range = part.host_range().expect("rank 0 fills standalone front");
    let table_at = 1_514_566_144usize.next_multiple_of(4096);
    assert_eq!(range, 0..(table_at + words) as u64);

    // 1. Valid pack: away().pieces skips every byte of embed (0..words) and passes only the card tail.
    let pack = Pack::open(&path).unwrap();
    let away = part.away();
    let mut card_bytes = 0u64;
    let mut storage = vec![0u8; 2 * (BLOCK + PAGE)];
    let (a, b) = storage.split_at_mut(BLOCK + PAGE);
    let mut bufs = [aligned(a, BLOCK).unwrap(), aligned(b, BLOCK).unwrap()];
    pack.with_blocks(2, &mut bufs, |blocks| {
        for block in blocks {
            let block = block?;
            let begin = block.offset as u64;
            let end = begin + block.bytes().len() as u64;
            for piece in away.pieces(begin..end) {
                assert!(piece.start >= words as u64, "table byte {piece:?} would be copied to card");
                card_bytes += piece.end - piece.start;
            }
        }
        Ok(())
    }).unwrap();
    assert_eq!(card_bytes, (data_bytes - words) as u64);

    // 2. Valid pack: fill_host zeroes the stage rail prefix and copies the verified words' table.
    let mut host = vec![0xa5u8; range.end as usize];
    part.fill_host(&pack, &mut host).unwrap();
    assert!(host[..table_at].iter().all(|&b| b == 0), "stage rails must begin zeroed");
    assert_eq!(&host[table_at..table_at + 8], b"WORDS000");
    assert_eq!(&host[table_at + 7 * BLOCK + 1234..table_at + 7 * BLOCK + 1242], b"BLOCK007");
    assert_eq!(&host[table_at + words - 8..table_at + words], b"ENDTABLE");

    // 3. Damaged copy: flip one byte inside block 7 of embed.weight -> both fill_host and block loader stop with a plain CRC line.
    let damaged = OpenOptions::new().write(true).open(&path).unwrap();
    damaged.write_all_at(b"X", (start + 7 * BLOCK + 1234) as u64).unwrap();
    let why = part.fill_host(&pack, &mut host).unwrap_err();
    assert!(why.contains("the words' table:") && why.contains("card 0 block 7 CRC-32C"), "{why}");
    let load_err = pack.with_blocks(2, &mut bufs, |blocks| {
        for block in blocks {
            let _ = block?;
        }
        Ok(())
    }).unwrap_err();
    let bad = load_err.into_inner().unwrap().downcast::<BadBlock>().unwrap();
    assert_eq!((bad.rank, bad.block), (0, 7));

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn twelve_card_packed_scales_save_hbm_and_bind_packed_doors() {
    use doors::Launch;
    use model::{Family, Part, Step, Wishes};
    use pack::deepseek::{BALANCED_YP, DEFAULT_YP};
    use units::Pos;

    let root = json::parse(include_bytes!("1214.json")).unwrap();
    let config = root.at("config").object().unwrap();
    let room = 31_998u64 << 20;
    for yp in [DEFAULT_YP, BALANCED_YP] {
        let family = deepseek::DeepSeek::with_planes_cut(config, yp).unwrap();
        let fit = family
            .fit(room, &Wishes { longest: Some(Pos(524_288)), chats: Some(8), ..Wishes::default() })
            .unwrap();
        // Packed 3.2-bit scales on load save 62,128,128 B/layer (-869.8 MB on 14L, -931.9 MB on 15L, -745.5 MB on 12L).
        // 14/29/40 board Y (15 layers) rises from ~1,100 MiB to >1,980 MiB headroom at 8 x 524,288.
        if yp == BALANCED_YP {
            assert!(room - fit.parts[4].plan().here > (1980 << 20), "expected >1,980 MiB headroom on Y");
        }
        for (rank, part) in fit.parts.iter().enumerate() {
            let layers = [14u64, (yp - 14) as u64, (40 - yp) as u64][rank / 4];
            let raw_scales = layers * 384 * (1152 * 160 + 5120 * 18);
            assert_eq!(part.away().bytes(), raw_scales, "yp={yp} rank={rank}");
            let mut saw_read = 0usize;
            for step in part.steps(&part.others()[0]) {
                if let Step::Run(Launch::ExpertsFlashRead(d)) = step {
                    assert_eq!(d.gate_scale.bytes, 384 * 1152 * 8 * 8);
                    assert_eq!(d.down_scale.bytes, 384 * 5120 * 8);
                    saw_read += 1;
                }
            }
            assert_eq!(saw_read, layers as usize, "yp={yp} rank={rank}");
        }
    }
}
