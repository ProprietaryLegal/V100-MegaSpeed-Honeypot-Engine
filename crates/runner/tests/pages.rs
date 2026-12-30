// SPDX-License-Identifier: Apache-2.0
//! Exercise desk orders on real-sized Muse planes, without a driver.
use desk::*;
use doors::{On, Spot};
use runner::{PageLayout, PagePool};

const ROW: usize = 2 * 128 * 2;
const COMMON: usize = 212_992;
const WINDOW: usize = 638_976;

fn round_trip(spoil: bool) {
    let plan = StorePlan {
        cards: 1,
        common: HostPool { pages: 8, copy: Time(18) },
        window: HostPool { pages: 4, copy: Time(54) },
        setup: Time(10),
    };
    let mut size = 0;
    let mut pool = |pages: u32, layers: usize| {
        let planes = (0..2 * layers)
            .map(|_| {
                let bytes = u64::from(pages * PAGE) * ROW as u64;
                let at = size;
                size += bytes;
                Spot { on: On::Here, at, bytes }
            })
            .collect();
        PagePool { pages, unit: model::PageUnit::Row, planes }
    };
    let layout = PageLayout::new(plan, pool(4, 13), pool(3, 39)).unwrap();
    assert_eq!(size as usize, COMMON * 4 + WINDOW * 3);
    assert_eq!(layout.bytes(), COMMON * 8 + WINDOW * 4);
    let mut device = vec![0; size as usize];
    let mut host = vec![0; layout.bytes()];
    let model = Batching {
        company: vec![],
        common: 4,
        window: Window::Paged { pages: 3, rows: Rows(16) },
        drafts: vec![Rows(0)],
        read: vec![Pass::new(16, 1000)],
        write: vec![Pass::new(1, 50)],
        max_wait: Time(1100),
        mixed: false,
    };
    let mut desk = Desk::new(model, Settings { slots: 1, longest: Pos(64), company_us: 0 }).with_store(plan);
    let mut loads = 0;
    for (first, start) in [(1, 0), (100, 0), (1, 62)] {
        let question =
            Question { more: None, prompt: (first..first + 63).map(Word).collect(), most: Rows(1), draw: Draw::Greedy, ends: Default::default() };
        desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        let mut tables = [[PageNo(u32::MAX); 4]; 2];
        let mut from = start;
        while let Some(cmd) = desk.next_command(Time(0)) {
            let save = matches!(cmd, Command::SavePages(_));
            match cmd {
                Command::Pass(Order::Read { piece, chunks }) => {
                    let [Chunk::Read(p)] = &chunks[..] else { panic!() };
                    assert_eq!(p.from, Pos(from));
                    from += p.rows.0;
                    for (k, pages) in [&p.pages.common, &p.pages.window].into_iter().enumerate() {
                        assert!(pages.fork.is_none());
                        let at = (pages.first.0 / PAGE) as usize;
                        tables[k][at..at + pages.add.len()].copy_from_slice(&pages.add);
                        let (base, planes, cap, low) =
                            if k == 0 { (0, 26, 4, 0) } else { (4 * COMMON, 78, 3, p.from.0.saturating_sub(16)) };
                        for i in low..from {
                            let no = tables[k][(i / PAGE) as usize].0;
                            for layer in 0..planes {
                                let row = (layer * cap * 16) + (no * PAGE + i % PAGE) as usize;
                                let at = base + row * ROW;
                                let bytes = &mut device[at..at + ROW];
                                let want = (first + i) as u8 ^ layer as u8 ^ k as u8;
                                if i >= p.from.0 && i >= pages.read_only.0 {
                                    bytes.fill(want);
                                } else {
                                    assert!(bytes.iter().all(|&b| b == want), "wrong restored row");
                                }
                            }
                        }
                    }
                    let said = p.last.map(|_| Said { logs: None, words: vec![Word(0)], drafts: Drafts::default() });
                    desk.done(piece, said.into_iter().collect());
                }
                Command::LoadPages(t) | Command::SavePages(t) => {
                    if !save {
                        loads += 1;
                        if spoil {
                            host[0] ^= 1;
                        }
                    }
                    let mut amount = 0;
                    let mut calls = 0;
                    layout
                        .spans(&t, |spot, offset| {
                            let a = &mut device[spot.at as usize..spot.end() as usize];
                            let b = &mut host[offset..offset + a.len()];
                            if save {
                                b.copy_from_slice(a);
                            } else {
                                a.copy_from_slice(b);
                            }
                            amount += a.len();
                            calls += 1;
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(amount, (63 * COMMON + 31 * WINDOW) / 16);
                    if save && first == 1 {
                        assert!(calls < 26 * 4 + 78 * 2, "no contiguous spans combined");
                        assert_eq!(host[63 * ROW], 0, "copied an uncommitted row");
                    }
                    desk.copied(t.piece, CardNo(0));
                }
                _ => panic!("one word per chat"),
            }
        }
        assert_eq!(from, 63);
        assert!(desk.is_idle());
    }
    assert_eq!(loads, 1);
}

#[test]
fn across_eviction() {
    round_trip(false)
}

#[test]
#[should_panic(expected = "wrong restored row")]
fn corrupt_one_saved_byte() {
    round_trip(true)
}

/// In how many pieces a text is saved and comes back once the pools of the cards and of the host have been full. One plane a pool: a piece is one copy.
#[test]
fn a_pool_that_has_been_full_does_not_scatter_a_chat() {
    const TEXT: u32 = 6000;
    let host = |pages, copy| HostPool { pages, copy: Time(copy) };
    // The cards have room for three such texts, the host for six.
    let plan = StorePlan { cards: 1, common: host(6 * 376, 1), window: host(6 * 33, 1), setup: Time(1) };
    let (common, window) = (3 * 376 + 100, 3 * 33 + 90);
    let pool = |pages: u32, at: u64| PagePool { pages, unit: model::PageUnit::Row, planes: vec![Spot { on: On::Here, at, bytes: u64::from(pages * PAGE) }] };
    let layout = PageLayout::new(plan, pool(common, 0), pool(window, 1 << 20)).unwrap();
    let model = Batching {
        company: vec![],
        common,
        window: Window::Paged { pages: window, rows: Rows(512) },
        drafts: vec![Rows(0)],
        read: vec![Pass::new(1024, 1000)],
        write: vec![Pass::new(1, 50)],
        max_wait: Time(1100),
        mixed: false,
    };
    let mut desk = Desk::new(model, Settings { slots: 1, longest: Pos(8192), company_us: 0 }).with_store(plan);
    let mut pieces = [vec![], vec![]];
    // Eleven texts, and then one of them comes back. The host has the last six, the cards the last three.
    for first in (0..11).chain([6]) {
        let prompt = (0..TEXT).map(|i| Word(1 + first * 10_000 + i)).collect();
        let question = Question { more: None, prompt, most: Rows(1), draw: Draw::Greedy, ends: Default::default() };
        desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        while let Some(command) = desk.next_command(Time(0)) {
            match &command {
                Command::Pass(order) => {
                    desk.tidy();
                    let said = order.answers().iter().map(|_| Said { logs: None, words: vec![Word(0)], drafts: Drafts::default() }).collect();
                    desk.done(order.piece(), said);
                }
                Command::SavePages(t) | Command::LoadPages(t) => {
                    let (mut n, mut rows) = (0, 0);
                    layout.spans(t, |spot, _| { n += 1; rows += spot.bytes; Ok(()) }).unwrap();
                    pieces[usize::from(matches!(command, Command::LoadPages(_)))].push((n, rows));
                    desk.copied(t.piece, CardNo(0));
                }
            }
        }
    }
    let [saves, fetches] = pieces;
    assert_eq!((saves.len(), fetches.len()), (11, 1));
    // 375 pages of the text and 33 of its window. A copy takes 64 pages at most, so 7 are the least. Nobody can do without a few more: the pool has seams.
    for (n, rows) in saves.into_iter().chain(fetches) {
        assert!(rows >= u64::from(TEXT) && n <= 3 * 7, "{n} pieces for {rows} rows");
    }
}
