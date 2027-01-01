// SPDX-License-Identifier: Apache-2.0
//! The real desk and the real plan of a pack, one chat writing beside one that is read, and every copy of an expert comes as soon as the account lets it. No step finds one where its own
//! prompt has left something.
use super::*;
use crate::Share;
use crate::one_board_tests::{beside, fit};
use crate::share::beside_experts;
use crate::strangers::{Who, Writer, touches};
use doors::{On, Use};
use model::Part;

/// What lies on a card, by who wrote it last: with the experts that came, and as if none had come.
#[derive(Default)]
struct Card {
    with: Who,
    without: Who,
    through: u64,
}

impl Card {
    /// Everything that the hand gives is there at once. How many of these copies went to lent places.
    fn copies(&mut self, hand: &mut Hand, by: Writer) -> usize {
        let mut lent = 0;
        while let Carry::Copy { to, .. } = hand.carry(self.through, false).unwrap() {
            self.with.write(to.at, to.end(), by);
            self.through += 1;
            lent += usize::from(!hand.met(&[to]).is_empty());
        }
        lent
    }
}

struct Dice(u32);

impl Dice {
    fn expert(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 16) % EXPERTS as u32
    }
}

fn follow(cards: usize, rows: u32) {
    let mut fit = fit(cards, 2, 65_536);
    let orders = beside(&fit, rows);
    let exchange: Mail = Vec::from_iter((0..cards / 4 * 22_020_096).map(|_| AtomicU32::new(0))).leak();
    let keepers = fit.parts.last().unwrap().keepers.clone();
    keepers.iter().zip(exchange.chunks(22_020_096)).for_each(|(keeper, words)| keeper.bind(words).unwrap());
    let mut dice = Dice(7);
    // Of each board its first card. The others have their arrays at the same addresses.
    let mut first: Vec<Card> = keepers.iter().map(|_| Card::default()).collect();
    let (mut lent, mut waited, mut taken) = (vec![0; keepers.len()], 0, 0);
    let mut parts = std::mem::take(&mut fit.parts);
    let letter = |parts: &mut [Share], order: &Order| {
        for part in parts {
            let mut room = vec![0; part.plan().letter as usize];
            let hand = part.m.hand.as_mut().unwrap();
            hand.letter(order, &mut Letter::new(&mut room));
            hand.clears();
        }
    };
    letter(&mut parts, &orders[0]);
    for (k, order) in orders.iter().enumerate() {
        // The next order has its letter before this one runs.
        orders.get(k + 1).into_iter().for_each(|next| letter(&mut parts, next));
        for (board, (keeper, card)) in keepers.iter().zip(&mut first).enumerate() {
            let words = keeper.words().unwrap();
            let own = &mut parts[4 * board..4 * board + 4];
            let chunk = prompt(order, board).map(|(p, ..)| p.chat);
            let gives = hands_over(order, board);
            let chat = match order {
                Order::Write { rounds, .. } => rounds[0].chat,
                Order::Part { work, .. } if chunk.is_none() && gives => work[board + 1].as_ref().unwrap().chunk.chat,
                _ => chunk.unwrap_or(desk::ChatNo(u32::MAX.into())),
            };
            let by = |door, field| Writer { chat: chat.0 as u32, piece: order.piece().0, door, field, rows: 0 };
            let program = own[0].steps(&own[0].shape(order));
            for step in &program {
                let named: Vec<_> = beside_experts(step).into_iter().map(|(_, spot)| spot).collect();
                let (door, all) = touches(step);
                let all: Vec<_> = all.into_iter().filter(|(_, _, spot)| spot.on == On::Here && spot.bytes > 0 && named.contains(spot)).collect();
                for &(how, field, spot) in all.iter().filter(|(how, ..)| !matches!(how, Use::Out)) {
                    for (at, end, _) in card.with.read(spot.at, spot.end()).filter(|(.., w)| w.door == "expert") {
                        let mut lost = card.without.read(at, end).filter(|(.., w)| w.chat == chat.0 as u32);
                        assert!(lost.next().is_none(), "{cards} cards, {rows} rows, board {board}, {:?}: {door}.{field} ({how:?}) finds an expert at {at}..{end}", order.piece());
                    }
                    let of_it = |who: &Who| who.read(spot.at, spot.end()).filter(|(.., w)| w.piece < order.piece().0 && w.chat == chat.0 as u32).count();
                    taken += usize::from(gives && !own[0].m.hand.as_ref().unwrap().met(&[spot]).is_empty() && of_it(&card.with) > 0);
                }
                for (_, field, spot) in all.into_iter().filter(|(how, ..)| !matches!(how, Use::In)) {
                    card.with.write(spot.at, spot.end(), by(door, field));
                    card.without.write(spot.at, spot.end(), by(door, field));
                }
            }
            match order {
                Order::Write { rounds, .. } => {
                    for (n, word) in words[room::log(&keeper.layers, order.piece())].iter().enumerate() {
                        let expert = if n % 36 < 6 * rounds[0].words.len() { dice.expert() } else { EXPERTS as u32 };
                        word.store(expert | (order.piece().0 as u32) << 9, Relaxed);
                    }
                    waited += usize::from(keeper.lock().unwrap().parked != Parked::None);
                }
                _ if chunk.is_some() => {
                    // The cards have exchanged nothing.
                    let board = keeper.lock().unwrap();
                    let [directory, history] = room::left(&keeper.layers, order.piece()).map(|area| &words[area]);
                    directory.iter().zip(board.stock.directory()).for_each(|(word, &place)| word.store(place as u32, Relaxed));
                    history.iter().zip(board.rule.told()).for_each(|(word, worth)| word.store(worth, Relaxed));
                }
                _ => (),
            }
            for part in own.iter_mut() {
                part.ended(order).unwrap();
            }
            own[0].thinks().unwrap();
            for (rank, part) in own.iter_mut().enumerate() {
                let hand = part.m.hand.as_mut().unwrap();
                let expert = Writer { chat: 0, piece: order.piece().0, door: "expert", field: "to", rows: 0 };
                // The other three only have to keep up.
                let came = if rank == 0 { card.copies(hand, expert) } else { Card { through: hand.given, ..Card::default() }.copies(hand, expert) };
                lent[board] += if rank == 0 { came } else { 0 };
            }
        }
    }
    assert!(lent.iter().all(|&copies| copies > 200), "{lent:?} copies to lent places");
    let two_boards_and_a_group = cards == 8 && rows > 512;
    assert_eq!((waited > 0, taken > 0), (two_boards_and_a_group, two_boards_and_a_group), "{waited} rounds while a group waited for the second board, and {taken} arrays read of what waited");
}

#[test]
fn no_expert_comes_where_a_prompt_has_left_something() {
    std::thread::scope(|all| {
        for (cards, rows) in [(4, 900), (4, 12_800), (8, 900), (8, 12_800), (8, 36_000)] {
            all.spawn(move || follow(cards, rows));
        }
    });
}

/// Faithful model of `kernels/experts/bank.cuh` (`choose`, `bring`, `arrange`, `promote`),
/// `kernels/experts/keep.cu` (`choose`, `forget`), `kernels/experts/placed.cuh` (`slot`),
/// and `kernels/experts/split_sweep.cu` (`split`), driven by real letters and steps.
mod bank_model {
    use super::*;
    use crate::places::Bank;
    use crate::strangers::answer;
    use crate::sweep_tests::family_for;
    use desk::{Ask, Command, Desk, Draw, Pos, Question, Rows, Time, Word};
    use doors::Launch;
    use model::{Family, Wishes};
    use pack::deepseek::words::{LAYER, PLANES, QUARTER};
    use std::collections::{BTreeMap, VecDeque};
    use crate::processor::service::clock;

    #[derive(Clone, Copy, Debug)]
    enum QueueTick {
        Main(u64),
        Write(u64),
        Back(u64),
        PassesBy,
    }

    struct RunnerEntry {
        order_idx: usize,
        order: Order,
        tick: QueueTick,
        on_card: bool,
        left: bool,
        clock_started: bool,
    }

    #[derive(Default)]
    struct CardQueues {
        line: VecDeque<RunnerEntry>,
        main_given: u64,
        back_given: u64,
        main_done: u64,
        back_ready: u64,
        back_done: u64,
        seen_main: u64,
        seen_back: u64,
        held_back_by_main: usize,
        held_back_by_back: usize,
        delayed_main_reads: usize,
        delayed_back_reads: usize,
    }

    impl CardQueues {
        fn push(&mut self, order_idx: usize, order: &Order, cards: usize, r: usize) {
            let board = r / 4;
            if order.passes_by(r, cards) {
                self.line.push_back(RunnerEntry {
                    order_idx,
                    order: order.clone(),
                    tick: QueueTick::PassesBy,
                    on_card: false,
                    left: true,
                    clock_started: false,
                });
                return;
            }
            let tick = if cards == 4 {
                self.main_given += 1;
                QueueTick::Main(self.main_given)
            } else if board == 0 && matches!(order, Order::Write { .. }) {
                self.main_given += 1;
                QueueTick::Write(self.main_given)
            } else {
                self.back_given += 1;
                QueueTick::Back(self.back_given)
            };
            self.line.push_back(RunnerEntry {
                order_idx,
                order: order.clone(),
                tick,
                on_card: true,
                left: false,
                clock_started: false,
            });
        }

        fn complete_gpu(&mut self, order_idx: usize, rng: Option<&mut Rng>) {
            let tick = self
                .line
                .iter()
                .find(|e| e.order_idx == order_idx)
                .expect("finished GPU order in runner line")
                .tick;
            match tick {
                QueueTick::Main(t) | QueueTick::Write(t) => {
                    self.main_done = self.main_done.max(t);
                }
                QueueTick::Back(t) => {
                    self.back_ready = self.back_ready.max(t);
                    if rng.is_none_or(|rng| rng.below(2) == 0) {
                        self.back_done = self.back_done.max(t);
                    }
                }
                QueueTick::PassesBy => (),
            }
        }

        fn advance_back_gpu(&mut self, rng: &mut Rng) {
            if self.back_done < self.back_ready {
                let gap = (self.back_ready - self.back_done) as usize;
                self.back_done += 1 + rng.below(gap) as u64;
            }
        }

        fn sample_ticks(&mut self, rng: Option<&mut Rng>) {
            match rng {
                None => {
                    self.back_done = self.back_ready;
                    self.seen_main = self.main_done;
                    self.seen_back = self.back_done;
                }
                Some(rng) => {
                    if self.seen_main < self.main_done {
                        if rng.below(3) != 0 {
                            let gap = (self.main_done - self.seen_main) as usize;
                            self.seen_main += 1 + rng.below(gap) as u64;
                        }
                        if self.seen_main < self.main_done {
                            self.delayed_main_reads += 1;
                        }
                    }
                    if self.seen_back < self.back_done {
                        if rng.below(3) != 0 {
                            let gap = (self.back_done - self.seen_back) as usize;
                            self.seen_back += 1 + rng.below(gap) as u64;
                        }
                        if self.seen_back < self.back_done {
                            self.delayed_back_reads += 1;
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn poll_runner_queues(
        seed: u64,
        cards: usize,
        r: usize,
        queues: &mut [CardQueues],
        parts: &mut [Share],
        gpu_done: &[usize],
        ended: &mut [usize],
        orders_total: usize,
        rng: Option<&mut Rng>,
    ) -> Result<(), String> {
        let q = &mut queues[r];
        q.sample_ticks(rng);
        let (m, b) = (q.seen_main, q.seen_back);
        let done_gpu = gpu_done[r];
        runner::walk_line(
            &mut q.line,
            m,
            b,
            |one, main, back| -> Result<(), String> {
                if !one.on_card {
                    return Ok(());
                }
                match one.tick {
                    QueueTick::Main(t) if t <= main => {
                        one.on_card = false;
                    }
                    QueueTick::Write(t) if t <= main => {
                        one.on_card = false;
                        one.clock_started = true;
                    }
                    QueueTick::Back(t) if t <= back => {
                        one.on_card = false;
                    }
                    _ => (),
                }
                Ok(())
            },
            |one| one.on_card,
            |one| &mut one.left,
            |one| {
                if one.order_idx >= done_gpu {
                    return Err(format!(
                        "seed {seed}, {cards} cards, after {orders_total} orders: card {r} reported {:?} before GPU finished it",
                        one.order.piece()
                    ));
                }
                parts[r].ended(&one.order).map_err(|why| {
                    format!(
                        "seed {seed}, {cards} cards, after {orders_total} orders, {:?}: ended failed: {why}",
                        one.order.piece()
                    )
                })
            },
        )?;
        let mut first_blocker: Option<QueueTick> = None;
        for one in &q.line {
            if let QueueTick::Write(t) = one.tick
                && t <= m
                && !one.clock_started
            {
                return Err(format!(
                    "seed {seed}, {cards} cards, after {orders_total} orders: card {r} missed receipt clock start for {:?}",
                    one.order.piece()
                ));
            }
            if one.on_card && first_blocker.is_none() {
                first_blocker = Some(one.tick);
            } else if !one.on_card && !one.left {
                match first_blocker {
                    Some(QueueTick::Main(_) | QueueTick::Write(_)) => q.held_back_by_main += 1,
                    Some(QueueTick::Back(_)) => q.held_back_by_back += 1,
                    _ => (),
                }
            }
        }
        while let Some(front) = q.line.front() {
            if front.on_card || !front.left {
                break;
            }
            if matches!(front.tick, QueueTick::Write(_)) && cards == 8 && gpu_done[r + 4] <= front.order_idx {
                break;
            }
            q.line.pop_front();
            ended[r] += 1;
        }
        Ok(())
    }

    const PIECES: usize = 12;
    const AHEAD: usize = runner::AHEAD;

    #[derive(Clone, Debug)]
    pub(super) struct BankTable {
        pub tag: i32,
        pub last_zeroed: Option<PieceNo>,
        pub at: [i32; EXPERTS],
        pub counted: i32,
        pub visits: [i32; EXPERTS],
        pub moves: Vec<(usize, usize, usize)>,
    }

    impl BankTable {
        /// Matches `Bank::begin`: `bank.head` starts filled with zeros.
        fn zero() -> Self {
            Self { tag: 0, last_zeroed: None, at: [0; EXPERTS], counted: 0, visits: [0; EXPERTS], moves: vec![] }
        }
    }

    struct Choice<'a> {
        last: bool,
        piece_no: PieceNo,
        layer: i32,
        piece: i32,
        rows: i32,
        first: i32,
        routed: i32,
        slots: i32,
        quota: i32,
        width: i32,
        table: Spot,
        arrivals: Spot,
        seed: u64,
        processor: Option<&'a [bool; EXPERTS]>,
    }

    #[derive(Clone, Debug)]
    struct Planned {
        layer: usize,
        present: Vec<(usize, bool, usize)>, // (expert, resident, place)
        late: Vec<(usize, bool, usize)>,
    }

    pub(super) use runner::RefillState;

    #[derive(Clone, Debug)]
    struct QueuedOrder {
        piece: PieceNo,
        shape: crate::share::Shape,
        forgets: bool,
        cleared_at: Option<u64>,
        dir_writes: Vec<(usize, i32)>,
        partner_dir_writes: Vec<(usize, i32)>,
        hist_writes: Vec<(usize, u32)>,
        tag_writes: Vec<(usize, i32)>,
    }

    /// Deterministic routing picks for a `(seed, layer, row)`: six distinct experts in `0..384`.
    pub(super) fn routes(seed: u64, layer: usize, row: usize) -> [u16; PICKS] {
        let mut x = seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add((layer as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .wrapping_add((row as u64).wrapping_mul(0x94d0_49bb_1331_11eb))
            ^ 0x2545_f491_4f6c_dd1d;
        let mut picks = [0u16; PICKS];
        let mut n = 0;
        while n < PICKS {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Bias half of picks toward 48 chat-favoured experts so `keep.cu` has real swaps to make.
            let cand = if (x & 1) == 0 {
                (((seed.wrapping_mul(31) + layer as u64 * 17) + ((x >> 8) % 48)) % EXPERTS as u64) as u16
            } else {
                ((x >> 16) % EXPERTS as u64) as u16
            };
            if !picks[..n].contains(&cand) {
                picks[n] = cand;
                n += 1;
            }
        }
        picks
    }

    fn plane_before(plane: usize) -> u64 {
        PLANES[..plane].iter().map(|&b| b as u64).sum()
    }

    fn piece_of(at: u64, bytes: u64, each: [(u64, u64); 4], count: u64) -> (usize, usize, usize) {
        let plane = (0..4)
            .rev()
            .find(|&p| {
                at >= each[p].1
                    && (at - each[p].1) % each[p].0 < PLANES[p] as u64
                    && (at - each[p].1) / each[p].0 < count
            })
            .unwrap_or_else(|| panic!("nothing begins at {at}"));
        let (step, first) = each[plane];
        let within = (at - first) % step;
        assert!(within.is_multiple_of(256 << 10) && within + bytes <= PLANES[plane] as u64);
        (((at - first) / step) as usize, plane, (within >> 18) as usize)
    }

    pub(super) struct SimCard {
        pub board: usize,
        pub rank: usize,
        pub layers: Range<usize>,
        pub pool: Pool,
        pub panel: Spot,
        pub bank: Option<Bank>,
        is_lent: Vec<bool>,
        pub directory: Vec<i32>,
        pub history: Vec<u32>,
        /// Partner layers 9..20 on board P (when paired reads are enabled).
        pub partner_dir: Vec<i32>,
        pub partner_hist: Vec<u32>,
        partner_dir_spots: [Option<Spot>; 11],
        /// Per pool place, per plane, per 256 KiB piece: which GLOBAL expert (`global_layer * 384 + id`) lies there.
        pub memory: Vec<[[Option<u16>; PIECES]; 4]>,
        /// Async `refills.queue` state and pending layer refills: `(layer, Vec<(global_expert, place)>)`.
        pub refill_state: RefillState,
        pub refill_queue: VecDeque<(i32, Vec<(usize, usize)>)>,
        /// Places currently overwritten with partner experts (from `refill(9..20)` until `refill(29..40)` finishes).
        pub loaned_places: Vec<bool>,
        pub loans_opened: usize,
        pub loans_closed: usize,
        pub tables: [BankTable; 2],
        pub arrivals: [[Vec<(usize, usize)>; 10]; 2],
        /// Per bank slot, per half (0 = Gate/Up, 1 = Down): `(global_layer, expert)` brought by `BankBring`.
        pub bank_pool: Vec<[Option<(usize, usize)>; 2]>,
        /// Un-waited `Beside::queue` copies currently in flight to `bank.pool`, by half (0 = Up, 1 = Down).
        pub beside_coming: [Option<(PieceNo, usize)>; 2],
        /// Runner's card-side event ordering between `Beside` and `Carrier`. `None` simulates the un-ordered bug.
        pub bank_order: Option<runner::bank::BankOrder>,
        pub last_head_start_chat: Option<desk::ChatNo>,
        pub selected: Option<[bool; EXPERTS]>,
        planned: Option<Planned>,
        pub copies: VecDeque<(Spot, Spot)>,
        pub through: u64,
        line: VecDeque<QueuedOrder>,
        active: Option<(Order, QueuedOrder)>,
        pub bank_chooses: usize,
        pub bank_rests: usize,
        pub forgets_seen: usize,
        pub forgets_zeroed_bank: usize,
        pub tag_zeros: usize,
        pub carried_to_bank: usize,
        pub carried_to_keys: usize,
        pub head_starts: usize,
        pub carrier_waited_beside: usize,
        pub reused_same_chat: usize,
        pub reused_other_chat: usize,
        pub running: bool,
    }

    impl SimCard {
        pub(super) fn new(part: &Share, keeper: &Keeper) -> Self {
            Self::with_ordering(part, keeper, true)
        }

        pub(super) fn with_ordering(part: &Share, keeper: &Keeper, order_bank: bool) -> Self {
            let pool = part.m.pool.expect("offloaded pool");
            let panel = part.m.panels.expect("offloaded panel");
            let bank = part.m.bank;
            let layers = keeper.layers.clone();
            let dir_spot = pool.directory();
            let mut directory = vec![-1i32; layers.len() * EXPERTS];
            for (spot, bytes) in &part.m.plan.fixed {
                if spot.on == On::Here && spot.at >= dir_spot.at && spot.end() <= dir_spot.end() {
                    let first = ((spot.at - dir_spot.at) / 4) as usize;
                    for (k, word) in model::numbers(bytes).enumerate() {
                        directory[first + k] = word;
                    }
                }
            }
            let mut partner_dir = vec![-1i32; 11 * EXPERTS];
            let mut partner_dir_spots = [None; 11];
            if part.m.stage == crate::Stage::Last {
                for (k, layer) in (9..20).enumerate() {
                    if let Some(cache) = part.m.caches.get(&layer) {
                        let spot = cache.directory();
                        partner_dir_spots[k] = Some(spot);
                        for (fixed_spot, bytes) in &part.m.plan.fixed {
                            if fixed_spot.on == On::Here && fixed_spot.at == spot.at && fixed_spot.bytes == spot.bytes {
                                for (i, word) in model::numbers(bytes).enumerate() {
                                    partner_dir[k * EXPERTS + i] = word;
                                }
                            }
                        }
                    }
                }
            }
            let total_places = pool.places() as usize;
            let mut is_lent = vec![false; total_places];
            for &place in &keeper.places.lent {
                is_lent[usize::from(place)] = true;
            }
            let mut memory = vec![[[None; PIECES]; 4]; total_places];
            for (expert, &place) in directory.iter().enumerate() {
                if place >= 0 {
                    let global = (layers.start * EXPERTS + expert) as u16;
                    memory[place as usize] = [[Some(global); PIECES]; 4];
                }
            }
            let bank_width = bank.map_or(0, |b| b.width as usize);
            Self {
                board: part.m.rank.index() / 4,
                rank: part.m.rank.index() % 4,
                layers,
                pool,
                panel,
                bank,
                is_lent,
                directory,
                history: vec![0u32; keeper.layers.len() * EXPERTS],
                partner_dir,
                partner_hist: vec![0u32; 11 * EXPERTS],
                partner_dir_spots,
                memory,
                refill_state: RefillState::Free,
                refill_queue: VecDeque::new(),
                loaned_places: vec![false; total_places],
                loans_opened: 0,
                loans_closed: 0,
                tables: [BankTable::zero(), BankTable::zero()],
                arrivals: std::array::from_fn(|_| std::array::from_fn(|_| vec![])),
                bank_pool: vec![[None; 2]; bank_width],
                beside_coming: [None; 2],
                bank_order: order_bank.then(runner::bank::BankOrder::default),
                last_head_start_chat: None,
                selected: None,
                planned: None,
                copies: VecDeque::new(),
                through: 0,
                line: VecDeque::new(),
                active: None,
                bank_chooses: 0,
                bank_rests: 0,
                forgets_seen: 0,
                forgets_zeroed_bank: 0,
                tag_zeros: 0,
                carried_to_bank: 0,
                carried_to_keys: 0,
                head_starts: 0,
                carrier_waited_beside: 0,
                reused_same_chat: 0,
                reused_other_chat: 0,
                running: false,
            }
        }

        pub(super) fn letter(&mut self, part: &mut Share, order: &Order) {
            let shape = part.shape(order);
            let mut room = vec![0u8; part.plan().letter as usize];
            let mut letter = Letter::new(&mut room);
            let hand = part.m.hand.as_mut().unwrap();
            let forgets = hand.letter(order, &mut letter);
            let dir_spot = self.pool.directory();
            let hist_spot = self.pool.history();
            let mut dir_writes = vec![];
            let mut partner_dir_writes = vec![];
            let mut hist_writes = vec![];
            let mut tag_writes = vec![];
            let parts = letter.parts().to_vec();
            let dir_end = dir_spot.end();
            let hist_end = hist_spot.end();
            for &(to, from) in &parts {
                if to.on != On::Here {
                    continue;
                }
                let bytes = &room[from..from + to.bytes as usize];
                for (k, word) in model::numbers(bytes).enumerate() {
                    let addr = to.at + 4 * k as u64;
                    if addr >= dir_spot.at && addr < dir_end {
                        dir_writes.push((((addr - dir_spot.at) / 4) as usize, word));
                    } else if addr >= hist_spot.at && addr < hist_end {
                        hist_writes.push((((addr - hist_spot.at) / 4) as usize, word as u32));
                    } else if let Some((p_idx, p_spot)) = self
                        .partner_dir_spots
                        .iter()
                        .enumerate()
                        .find_map(|(i, s)| s.filter(|s| addr >= s.at && addr < s.end()).map(|s| (i, s)))
                    {
                        partner_dir_writes.push((p_idx * EXPERTS + ((addr - p_spot.at) / 4) as usize, word));
                    } else if let Some(bank) = self.bank
                        && addr >= bank.head.at
                        && addr < bank.head.end()
                    {
                        let tags = bank.tags();
                        let t = tags.iter().position(|&tag| tag.at == addr).unwrap_or_else(|| {
                            panic!("unexpected letter write to bank.head at {addr}")
                        });
                        tag_writes.push((t, word));
                    }
                }
            }
            // Model card-side `Bank::clear`: records `cleared` at the current carrier submission point so
            // `main` (and `beside`) wait on all carrier copies submitted so far without blocking the host.
            let cleared_at = part.clears().then(|| {
                if let Some(order) = &mut self.bank_order {
                    order.cleared();
                }
                self.through + self.copies.len() as u64
            });
            self.line.push_back(QueuedOrder { piece: order.piece(), shape, forgets, cleared_at, dir_writes, partner_dir_writes, hist_writes, tag_writes });
        }

        pub(super) fn carries(&mut self, part: &mut Share, keeper: &Keeper, between: bool) -> Result<(), String> {
            let hand = part.m.hand.as_mut().unwrap();
            while self.copies.len() < AHEAD {
                let Carry::Copy { to, from } = hand.carry(self.through, between).unwrap() else { return Ok(()) };
                assert_eq!(to.on, On::Here);
                if let Some(order) = &mut self.bank_order {
                    let waits = order.carrier_copy(to);
                    for (h, wait) in waits.into_iter().enumerate() {
                        if wait {
                            // `carrier.queue.after(&beside.come[h])`: beside copy to half `h` completes before this copy starts.
                            self.beside_coming[h] = None;
                            self.carrier_waited_beside += 1;
                        }
                    }
                }
                let (place, plane, nth) = piece_of(
                    to.at - self.pool.place(0).at,
                    to.bytes,
                    std::array::from_fn(|p| (QUARTER as u64, plane_before(p))),
                    self.memory.len() as u64,
                );
                if self.running && self.directory.contains(&(place as i32)) {
                    return Err(format!(
                        "board {} rank {}: carrier copy overwrites place {place} while a running order reads it",
                        self.board, self.rank
                    ));
                }
                if self.loaned_places[place]
                    || self.refill_queue.iter().any(|(_, pairs)| pairs.iter().any(|&(_, p)| p == place))
                {
                    return Err(format!(
                        "board {} rank {}: carrier copy races with loaned or refilling place {place}",
                        self.board, self.rank
                    ));
                }
                self.memory[place][plane][nth] = None;
                if let Some(bank) = self.bank
                    && to.meets(bank.pool)
                {
                    self.carried_to_bank += 1;
                    self.check_beside_race(bank, to, "carrier start")?;
                    self.spoil_bank_pool(bank, to);
                }
                if keeper.places.keys.iter().any(|k| usize::from(k.place) == place) {
                    self.carried_to_keys += 1;
                }
                self.copies.push_back((to, from));
            }
            Ok(())
        }

        fn check_beside_race(&self, bank: Bank, spot: Spot, when: &str) -> Result<(), String> {
            let up_bytes = (PLANES[0] as u64 + PLANES[1] as u64) * bank.width;
            let up = bank.pool.part(0, up_bytes);
            let down = bank.pool.from(up_bytes);
            if spot.meets(up)
                && let Some((by, layer)) = self.beside_coming[0]
            {
                return Err(format!(
                    "board {} rank {}: {when} to bank.pool[Up] races with un-waited Beside BankBring from {by:?} (layer {layer})",
                    self.board, self.rank
                ));
            }
            if spot.meets(down)
                && let Some((by, layer)) = self.beside_coming[1]
            {
                return Err(format!(
                    "board {} rank {}: {when} to bank.pool[Down] races with un-waited Beside BankBring from {by:?} (layer {layer})",
                    self.board, self.rank
                ));
            }
            Ok(())
        }

        fn spoil_bank_pool(&mut self, bank: Bank, spot: Spot) {
            let up_bytes = (PLANES[0] as u64 + PLANES[1] as u64) * bank.width;
            let up = bank.pool.part(0, up_bytes);
            let down = bank.pool.from(up_bytes);
            if spot.meets(up) {
                for slot in &mut self.bank_pool {
                    slot[0] = None;
                }
            }
            if spot.meets(down) {
                for slot in &mut self.bank_pool {
                    slot[1] = None;
                }
            }
        }

        pub(super) fn arrive(&mut self) -> Result<(), String> {
            let Some((to, from)) = self.copies.pop_front() else { return Ok(()) };
            self.through += 1;
            let (place, plane, nth) = piece_of(
                to.at - self.pool.place(0).at,
                to.bytes,
                std::array::from_fn(|p| (QUARTER as u64, plane_before(p))),
                self.memory.len() as u64,
            );
            if self.running && self.directory.contains(&(place as i32)) {
                return Err(format!(
                    "board {} rank {}: arriving copy overwrites place {place} while a running order reads it",
                    self.board, self.rank
                ));
            }
            if self.loaned_places[place]
                || self.refill_queue.iter().any(|(_, pairs)| pairs.iter().any(|&(_, p)| p == place))
            {
                return Err(format!(
                    "board {} rank {}: arriving carrier copy races with loaned or refilling place {place}",
                    self.board, self.rank
                ));
            }
            let layer = ((from.at - self.panel.at) / LAYER as u64) as usize;
            let at = (from.at - self.panel.at) % LAYER as u64;
            let (src_expert, src_plane, src_nth) = piece_of(
                at,
                from.bytes,
                std::array::from_fn(|p| (PLANES[p] as u64, 384 * plane_before(p))),
                EXPERTS as u64,
            );
            assert_eq!((from.on, plane, nth), (On::Host, src_plane, src_nth));
            let global = (self.layers.start + layer) * EXPERTS + src_expert;
            self.memory[place][plane][nth] = Some(global as u16);
            if let Some(bank) = self.bank
                && to.meets(bank.pool)
            {
                self.check_beside_race(bank, to, "carrier arrive")?;
                self.spoil_bank_pool(bank, to);
            }
            Ok(())
        }

        fn check_planes(&self, expert: usize, place: usize, planes: Range<usize>, when: &str) {
            for plane in planes {
                let pieces = &self.memory[place][plane];
                let count = (PLANES[plane] as u64).div_ceil(256 << 10) as usize;
                assert!(
                    pieces[..count].iter().all(|&p| p == Some(expert as u16)),
                    "{when}: expert {expert} in place {place} has incomplete/wrong plane {plane}: {:?}",
                    &pieces[..count]
                );
            }
        }

        fn check_whole(&self, expert: usize, place: usize, when: &str) {
            self.check_planes(expert, place, 0..4, when);
        }

        pub(super) fn step_refill(&mut self) -> Result<bool, String> {
            let Some((layer, pairs)) = self.refill_queue.pop_front() else {
                return Ok(false);
            };
            let pool_base = self.pool.place(0).at;
            for (global_expert, place) in pairs {
                let spot = Spot { on: On::Here, at: pool_base + place as u64 * QUARTER as u64, bytes: QUARTER as u64 };
                if self.copies.iter().any(|&(to, _)| to.meets(spot)) {
                    return Err(format!(
                        "board {} rank {}: refill of layer {layer} place {place} races with in-flight carrier copy",
                        self.board, self.rank
                    ));
                }
                self.memory[place] = [[Some(global_expert as u16); PIECES]; 4];
                self.loaned_places[place] = layer < 20;
            }
            Ok(true)
        }

        fn dir_of(&self, global_layer: usize) -> Result<(&[i32], &[u32]), String> {
            if self.layers.contains(&global_layer) {
                let local = global_layer - self.layers.start;
                Ok((&self.directory[local * EXPERTS..(local + 1) * EXPERTS], &self.history[local * EXPERTS..(local + 1) * EXPERTS]))
            } else if self.board == 1 && (9..20).contains(&global_layer) {
                let k = global_layer - 9;
                Ok((&self.partner_dir[k * EXPERTS..(k + 1) * EXPERTS], &self.partner_hist[k * EXPERTS..(k + 1) * EXPERTS]))
            } else {
                Err(format!("board {} rank {}: layer {global_layer} has no directory here", self.board, self.rank))
            }
        }

        fn dir_of_mut(&mut self, global_layer: usize) -> Result<(&mut [i32], &mut [u32]), String> {
            if self.layers.contains(&global_layer) {
                let local = global_layer - self.layers.start;
                Ok((&mut self.directory[local * EXPERTS..(local + 1) * EXPERTS], &mut self.history[local * EXPERTS..(local + 1) * EXPERTS]))
            } else if self.board == 1 && (9..20).contains(&global_layer) {
                let k = global_layer - 9;
                Ok((&mut self.partner_dir[k * EXPERTS..(k + 1) * EXPERTS], &mut self.partner_hist[k * EXPERTS..(k + 1) * EXPERTS]))
            } else {
                Err(format!("board {} rank {}: layer {global_layer} has no directory here", self.board, self.rank))
            }
        }

        fn global_layer_of_places(&self, places: Spot) -> Result<usize, String> {
            let dir_spot = self.pool.directory();
            if places.at >= dir_spot.at && places.end() <= dir_spot.end() {
                let local = ((places.at - dir_spot.at) / (EXPERTS as u64 * 4)) as usize;
                return Ok(self.layers.start + local);
            }
            if let Some(k) = self.partner_dir_spots.iter().position(|s| *s == Some(places)) {
                return Ok(9 + k);
            }
            Err(format!("board {} rank {}: unknown places spot {places:?}", self.board, self.rank))
        }

        fn check_directory(&self, slots: i32, keeper: &Keeper, when: &str) -> Result<(), String> {
            let mut taken = vec![false; self.memory.len()];
            let mut own_by_layer = vec![0u16; self.layers.len()];
            let free_of_loan = self.refill_state == RefillState::Free && self.refill_queue.is_empty();
            for (expert, &place) in self.directory.iter().enumerate() {
                if place == -1 {
                    continue;
                }
                if place < -1 || place >= slots || (place as usize) >= self.memory.len() {
                    return Err(format!(
                        "{when}: error 26 (placed::slot): expert {expert} has place {place} outside -1..{slots}"
                    ));
                }
                let p = place as usize;
                if std::mem::replace(&mut taken[p], true) {
                    return Err(format!("{when}: error 27 (duplicate place): two experts in place {p}"));
                }
                let pending_refill = self.refill_queue.iter().any(|(_, pairs)| pairs.iter().any(|&(_, q)| q == p));
                if free_of_loan {
                    if self.loaned_places[p] {
                        return Err(format!("{when}: place {p} still marked loaned after loan ended"));
                    }
                    self.check_whole(self.layers.start * EXPERTS + expert, p, when);
                } else if !self.loaned_places[p] && !pending_refill {
                    self.check_whole(self.layers.start * EXPERTS + expert, p, when);
                }
                if p >= usize::from(keeper.places.own.start) {
                    own_by_layer[expert / EXPERTS] += 1;
                }
            }
            if let Some(bank) = self.bank {
                for (local, &count) in own_by_layer.iter().enumerate() {
                    let global = self.layers.start + local;
                    if let Some(least) = crate::places::least(Some(bank), self.layers.clone(), global) {
                        assert!(
                            u64::from(count) >= least,
                            "{when}: layer {global} has {count} own experts < least {least}",
                        );
                    }
                }
            }
            Ok(())
        }

        fn choose(&mut self, c: Choice<'_>) -> Result<(), String> {
            let Choice { last, piece_no, layer, piece, rows, first, routed, slots, quota, width, table: table_spot, arrivals: arrivals_spot, seed: chunk_seed, processor } = c;
            let bank = self.bank.expect("BankChoose/BankRest without bank");
            assert_eq!(table_spot, bank.table(layer));
            let t_idx = (layer as usize) % 2;
            let list_idx = (0..10u64)
                .position(|k| bank.list(layer, k) == arrivals_spot)
                .expect("unknown arrivals list");
            let opens = !last && piece == 0;
            let table = &mut self.tables[t_idx];
            let ours = table.tag == layer + 1;
            let op = if last { "BankRest(choose<true>)" } else { "BankChoose(choose<false>)" };
            if !opens && !ours {
                let (got, zeroed) = (table.tag, table.last_zeroed);
                table.tag = 0;
                return Err(format!(
                    "error 26 in {op} at {piece_no:?}, board {} rank {}, layer {layer}, piece {piece}: bank table[{t_idx}].tag is {got} (last zeroed by {zeroed:?}), expected {}",
                    self.board, self.rank, layer + 1
                ));
            }
            if !opens && table.counted != first {
                let got = table.counted;
                table.tag = 0;
                return Err(format!(
                    "error 26 in {op} at {piece_no:?}, board {} rank {}, layer {layer}, piece {piece}: table[{t_idx}].counted is {got}, expected first={first}",
                    self.board, self.rank
                ));
            }
            let mut visits = if opens { [0i32; EXPERTS] } else { table.visits };
            for row in (first as usize)..(routed as usize) {
                for id in routes(chunk_seed, layer as usize, row) {
                    visits[usize::from(id)] += 1;
                }
            }
            let (dir, hist) = self.dir_of(layer as usize)?;
            let mut taken = vec![false; width as usize];
            let mut here = [-1i32; EXPERTS];
            for t in 0..EXPERTS {
                let slot = dir[t];
                if slot < -1 || slot >= slots {
                    self.tables[t_idx].tag = 0;
                    return Err(format!(
                        "error 26 (placed::slot) in {op} at {piece_no:?}, layer {layer}, expert {t}: slot {slot} outside -1..{slots}"
                    ));
                }
                let h = if (opens && !ours) || slot >= 0 { -1 } else { self.tables[t_idx].at[t] };
                if h < -1 || h >= width {
                    self.tables[t_idx].tag = 0;
                    return Err(format!(
                        "error 26 (bad bank place) in {op} at {piece_no:?}, layer {layer}, expert {t}: here={h} outside -1..{width}"
                    ));
                }
                if h >= 0 && std::mem::replace(&mut taken[h as usize], true) {
                    self.tables[t_idx].tag = 0;
                    return Err(format!(
                        "error 26 (duplicate bank place) in {op} at {piece_no:?}, layer {layer}, expert {t}: bank place {h} used twice"
                    ));
                }
                here[t] = h;
            }
            let mut wanted: Vec<(u64, usize)> = Vec::with_capacity(EXPERTS);
            for t in 0..EXPERTS {
                let is_wanted = dir[t] < 0
                    && here[t] < 0
                    && (!last || (visits[t] > 0 && !processor.is_some_and(|p| p[t])));
                if is_wanted {
                    let key = ((visits[t] as u64) << 40) | ((hist[t] as u64) << 9) | ((EXPERTS - t) as u64);
                    wanted.push((key, t));
                }
            }
            wanted.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
            let limit = (if last { width } else { quota }) as usize;
            let mut comes = [false; EXPERTS];
            for &(_, t) in wanted.iter().take(limit) {
                comes[t] = true;
            }
            let arrivals = &mut self.arrivals[t_idx][list_idx];
            arrivals.clear();
            let mut next_free = 0usize;
            for t in 0..EXPERTS {
                if !comes[t] {
                    continue;
                }
                while next_free < width as usize && taken[next_free] {
                    next_free += 1;
                }
                if next_free >= width as usize {
                    self.tables[t_idx].tag = 0;
                    return Err(format!(
                        "error 26 (bank full) in {op} at {piece_no:?}, layer {layer}, expert {t}: no free bank slot in width {width}"
                    ));
                }
                taken[next_free] = true;
                here[t] = next_free as i32;
                arrivals.push((t, next_free));
                next_free += 1;
            }
            let table = &mut self.tables[t_idx];
            table.at = here;
            table.visits = visits;
            table.counted = routed;
            table.tag = layer + 1;
            assert!(rows >= routed);
            Ok(())
        }

        fn arrange(
            &mut self,
            piece_no: PieceNo,
            layer: i32,
            slots: i32,
            width: i32,
            processor: Option<&[bool; EXPERTS]>,
        ) -> Result<(), String> {
            let t_idx = (layer as usize) % 2;
            if self.tables[t_idx].tag != layer + 1 {
                return Err(format!(
                    "error 26 in arrange at {piece_no:?}, layer {layer}: tag is {}, expected {}",
                    self.tables[t_idx].tag,
                    layer + 1
                ));
            }
            let mut late = [false; EXPERTS];
            for &(expert, _) in &self.arrivals[t_idx][9] {
                late[expert] = true;
            }
            let (dir, _) = self.dir_of(layer as usize)?;
            let dir: [i32; EXPERTS] = dir.try_into().unwrap();
            let table = &mut self.tables[t_idx];
            let (mut present_plan, mut late_plan) = (vec![], vec![]);
            for t in 0..EXPERTS {
                let slot = dir[t];
                if slot < -1 || slot >= slots {
                    return Err(format!("error 26 (placed::slot) in arrange at {piece_no:?}, layer {layer}, expert {t}: slot {slot}"));
                }
                let routes = table.visits[t];
                let skipped = processor.is_some_and(|p| p[t]);
                let tiles = if skipped { 0 } else { (routes + 47) / 48 };
                if tiles > 0 {
                    let place = if slot >= 0 { slot } else { table.at[t] };
                    if slot < 0 && (place < 0 || place >= width) {
                        return Err(format!(
                            "error 26 (arrange missing bank place) at {piece_no:?}, layer {layer}, expert {t}: place {place} outside 0..{width}"
                        ));
                    }
                    let item = (t, slot >= 0, place as usize);
                    if late[t] { late_plan.push(item); } else { present_plan.push(item); }
                }
            }
            table.tag = 0;
            self.planned = Some(Planned { layer: layer as usize, present: present_plan, late: late_plan });
            Ok(())
        }

        /// Mirrors `keep.cu:choose<false>` for one layer.
        fn keep_choose(
            &mut self,
            global_layer: usize,
            rows: usize,
            slots: i32,
            chunk_seed: u64,
            processor: Option<&[bool; EXPERTS]>,
        ) -> Result<Vec<(usize, usize, usize)>, String> {
            let (dir, hist) = self.dir_of_mut(global_layer)?;
            let mut taken = vec![false; slots as usize];
            let mut residents = 0usize;
            for &slot in dir.iter() {
                if slot < -1 || slot >= slots {
                    return Err(format!("error 27 (keep.cu bad slot): {slot}"));
                }
                if slot >= 0 {
                    if std::mem::replace(&mut taken[slot as usize], true) {
                        return Err(format!("error 27 (keep.cu duplicate slot): {slot}"));
                    }
                    residents += 1;
                }
            }
            let mut visits = [0i32; EXPERTS];
            // Exact decay for small chunks; for large groups, visit counts + bounded history update.
            let step = rows.max(1);
            let sample_rows = step.min(128);
            let scale = (step / sample_rows).max(1) as i32;
            for r in 0..sample_rows {
                let row = r * step / sample_rows;
                let picks = routes(chunk_seed, global_layer, row);
                for &id in &picks {
                    visits[usize::from(id)] += scale;
                }
                for (id, slot_hist) in hist.iter_mut().enumerate() {
                    let used = picks.contains(&(id as u16));
                    let s = *slot_hist;
                    *slot_hist = s - ((3 * s + 1023) >> 10) + if used { 65536 } else { 0 };
                }
            }
            if let Some(proc_flags) = processor {
                for id in 0..EXPERTS {
                    if proc_flags[id] {
                        visits[id] = 0;
                    }
                }
            }
            let tall = if rows < 1536 { 32 } else { 40 };
            let mut keyed: Vec<(u64, usize)> = (0..EXPERTS)
                .map(|id| {
                    let slot = dir[id];
                    let v = visits[id];
                    let key = if slot < 0 && v == 0 {
                        0
                    } else {
                        let saved = ((v + tall - 1) / tall - i32::from(slot < 0)) as u64;
                        (saved << 36) + (u64::from(hist[id]) << 10) + if slot >= 0 { 512 } else { 0 } + (EXPERTS - id) as u64
                    };
                    (key, id)
                })
                .collect();
            keyed.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
            let mut enter = vec![];
            let mut leave = vec![];
            for (rank, &(_, id)) in keyed.iter().enumerate() {
                if rank < residents && dir[id] < 0 {
                    enter.push(id);
                } else if rank >= residents && dir[id] >= 0 {
                    leave.push(id);
                }
            }
            enter.sort_unstable();
            leave.sort_unstable();
            assert_eq!(enter.len(), leave.len());
            let mut moves = Vec::with_capacity(enter.len());
            for (old_id, next_id) in leave.into_iter().zip(enter) {
                let slot = dir[old_id] as usize;
                dir[old_id] = -1;
                moves.push((old_id, next_id, slot));
            }
            Ok(moves)
        }

        pub(super) fn start_order(&mut self, keeper: &Keeper, order: &Order) -> Result<(), String> {
            assert!(!self.running);
            let queued = self.line.pop_front().expect("order in line");
            assert_eq!(queued.piece, order.piece());
            if let Some(at) = queued.cleared_at {
                while self.through < at {
                    self.arrive()?;
                }
            }
            for &(at, word) in &queued.dir_writes {
                self.directory[at] = word;
            }
            for &(at, word) in &queued.partner_dir_writes {
                self.partner_dir[at] = word;
            }
            for &(at, word) in &queued.hist_writes {
                self.history[at] = word;
            }
            for &(k, val) in &queued.tag_writes {
                self.tables[k].tag = val;
                if val == 0 {
                    self.tables[k].last_zeroed = Some(order.piece());
                    self.tag_zeros += 1;
                }
            }
            // `Pool::forget` is always step 0 of `Share::program`, before any step writes keys or lent arrays.
            if queued.forgets {
                let Step::Run(Launch::ExpertsForget(d)) = self.pool.forget() else { unreachable!() };
                assert_eq!(d.places, self.pool.directory());
                assert_eq!(d.count as usize, self.directory.len());
                self.forgets_seen += 1;
                if !queued.tag_writes.is_empty() {
                    self.forgets_zeroed_bank += 1;
                }
                for place in &mut self.directory {
                    if *place < d.own {
                        *place = -1;
                    }
                }
            }
            self.running = true;
            let when_begin = format!("board {} rank {} {:?} begin", self.board, self.rank, order.piece());
            self.check_directory(self.pool.places() as i32, keeper, &when_begin)?;
            // Keys grown by this order overwrite their `Beyond` places (after `Pool::forget`).
            if let Some((slot, words, _)) = reaches(order, self.board) {
                for keys in &keeper.places.keys {
                    if keys.slot == slot && keys.words < words {
                        let p = usize::from(keys.place);
                        if self.directory.contains(&(p as i32)) {
                            return Err(format!(
                                "{when_begin}: chat slot {slot} writes keys up to {words} into place {p} (border {}), still named by directory",
                                keys.words
                            ));
                        }
                        self.memory[p] = [[None; PIECES]; 4];
                    }
                }
            }
            self.active = Some((order.clone(), queued));
            Ok(())
        }

        pub(super) fn finish_order(&mut self, part: &Share, keeper: &Keeper) -> Result<(), String> {
            let (order, queued) = self.active.take().expect("running order");
            assert!(self.running);
            let chunk_seed = match prompt(&order, self.board) {
                Some((p, ..)) => p.no.0 ^ ((p.slot.0 as u64) << 32) ^ 0x55aa,
                None => order.piece().0,
            };
            let steps = part.steps(&queued.shape);
            let when_begin = format!("board {} rank {} {:?} steps", self.board, self.rank, order.piece());
            // Mirror `Rails::pass`: any non-empty pass joins an Opening or Finishing refill queue first.
            if !steps.is_empty() && let Some(next) = self.refill_state.join() {
                while self.step_refill()? {}
                if next == RefillState::Free {
                    self.loans_closed += 1;
                }
                self.refill_state = next;
            }
            let pool_base = self.pool.place(0).at;
            let pool_end = pool_base + self.memory.len() as u64 * QUARTER as u64;
            let works = Works::of(&order, self.board);
            let beside_scratch = part.m.hand.as_ref().unwrap().beside_scratch(works)?;
            for step in &steps {
                let (_, touched) = touches(step);
                let named_spots = beside_experts(step);
                for &(what, spot) in &named_spots {
                    if spot.on == On::Here && spot.bytes > 0 && beside_scratch.iter().any(|l| spot.meets(*l)) {
                        return Err(format!(
                            "{when_begin}: step touches {what} ({spot:?}) inside open lent scratch (works={works:?})"
                        ));
                    }
                }
                let named: Vec<_> = named_spots.into_iter().map(|(_, s)| s).collect();
                for (how, field, spot) in touched {
                    if spot.on == On::Here
                        && spot.bytes > 0
                        && !matches!(how, Use::In)
                        && spot.end() > pool_base
                        && spot.at < pool_end
                        && named.contains(&spot)
                    {
                        let lo = (spot.at.saturating_sub(pool_base) / QUARTER as u64) as usize;
                        let hi = (((spot.end() - 1).min(pool_end - 1) - pool_base) / QUARTER as u64) as usize;
                        for place in lo..=hi {
                            if self.is_lent[place] {
                                if self.directory.contains(&(place as i32)) {
                                    return Err(format!(
                                        "{when_begin}: step write to {field} ({spot:?}) overwrites resident directory place {place}"
                                    ));
                                }
                                let place_spot = self.pool.place(place as u64);
                                if self.copies.iter().any(|&(to, _)| to.meets(place_spot)) {
                                    return Err(format!(
                                        "{when_begin}: step write to {field} ({spot:?}) races with in-flight carrier copy to lent place {place}"
                                    ));
                                }
                                self.memory[place] = [[None; PIECES]; 4];
                            }
                        }
                    }
                }
                let Step::Run(launch) = step else { continue };
                match launch {
                    Launch::ExpertsForget(d) => {
                        assert_eq!(d.places, self.pool.directory());
                        assert_eq!(d.count as usize, self.directory.len());
                        self.forgets_seen += 1;
                        for place in &mut self.directory {
                            if *place < d.own {
                                *place = -1;
                            }
                        }
                    }
                    Launch::ExpertsBankChoose(d) => {
                        self.bank_chooses += 1;
                        if d.layer == 0 && d.piece == 0 && self.tables[0].tag == 1 {
                            let chat = prompt(&order, self.board).map(|(p, ..)| p.chat);
                            if chat.is_some() && chat == self.last_head_start_chat {
                                self.reused_same_chat += 1;
                            } else {
                                self.reused_other_chat += 1;
                            }
                        }
                        self.choose(Choice {
                            last: false,
                            piece_no: order.piece(),
                            layer: d.layer,
                            piece: d.piece,
                            rows: d.rows,
                            first: d.first,
                            routed: d.routed,
                            slots: d.slots,
                            quota: d.quota,
                            width: d.width,
                            table: d.table,
                            arrivals: d.arrivals,
                            seed: chunk_seed,
                            processor: None,
                        })?;
                    }
                    Launch::ExpertsRefill(d) => {
                        let next = self.refill_state.release(d.layer)?;
                        if d.layer == 9 {
                            self.loans_opened += 1;
                        }
                        self.refill_state = next;
                        let global_layer = self.global_layer_of_places(d.places)?;
                        assert_eq!(global_layer, d.layer as usize, "refill layer/places mismatch");
                        let (dir, _) = self.dir_of(global_layer)?;
                        let mut taken = vec![false; d.slots as usize];
                        let mut pairs = Vec::new();
                        let pool_base = self.pool.place(0).at;
                        for (expert, &slot) in dir.iter().enumerate() {
                            if slot == -1 {
                                continue;
                            }
                            if slot < 0 || slot >= d.slots || std::mem::replace(&mut taken[slot as usize], true) {
                                return Err(format!(
                                    "error 26 (refill bad/duplicate slot) at {:?}, layer {}: expert {expert} slot {slot}",
                                    order.piece(),
                                    d.layer
                                ));
                            }
                            let spot = Spot { on: On::Here, at: pool_base + slot as u64 * QUARTER as u64, bytes: QUARTER as u64 };
                            if self.copies.iter().any(|&(to, _)| to.meets(spot)) {
                                return Err(format!(
                                    "board {} rank {}: refill of layer {} place {slot} races with in-flight carrier copy",
                                    self.board, self.rank, d.layer
                                ));
                            }
                            pairs.push((global_layer * EXPERTS + expert, slot as usize));
                        }
                        self.refill_queue.push_back((d.layer, pairs));
                    }
                    Launch::ExpertsBankBring(d) => {
                        let bank = self.bank.expect("BankBring without bank");
                        let global_layer = if d.source.at >= self.panel.at {
                            self.layers.start + ((d.source.at - self.panel.at) / LAYER as u64) as usize
                        } else {
                            let partner_base = self.panel.at - 4 * 20 * LAYER as u64;
                            ((d.source.at - partner_base) / LAYER as u64) as usize
                        };
                        let t_idx = global_layer % 2;
                        let list_idx = (0..10u64)
                            .position(|k| bank.list(global_layer as i32, k) == d.arrivals)
                            .expect("BankBring unknown list");
                        let list = self.arrivals[t_idx][list_idx].clone();
                        if list.len() > d.width as usize {
                            return Err(format!(
                                "error 26 (arrivals.size > width) in BankBring at {:?}, layer {}: {} > {}",
                                order.piece(),
                                global_layer,
                                list.len(),
                                d.width
                            ));
                        }
                        // No resident Stock expert may lie in `bank.pool` when `BankBring` writes there.
                        for (expert, &place) in self.directory.iter().enumerate() {
                            if place >= 0 && self.pool.place(place as u64).meets(bank.pool) {
                                return Err(format!(
                                    "BankBring at {:?} overwrites resident Stock expert {expert} in lent place {place} inside bank.pool",
                                    order.piece()
                                ));
                            }
                        }
                        let halves = match d.half {
                            0 => 0..1,
                            1 => 1..2,
                            _ => 0..2,
                        };
                        if !list.is_empty() {
                            if let Some(bank_order) = &mut self.bank_order
                                && bank_order.beside_bring(d.pool, d.width as u64, halves.clone())
                            {
                                while !self.copies.is_empty() {
                                    self.arrive()?;
                                }
                            }
                            let spots = runner::bank::pool_halves(d.pool, d.width as u64);
                            for h in halves.clone() {
                                if self.copies.iter().any(|&(to, _)| to.meets(spots[h])) {
                                    return Err(format!(
                                        "board {} rank {}: BankBring at {:?} (layer {global_layer}) races with in-flight carrier copy to bank.pool half {h}",
                                        self.board, self.rank, order.piece()
                                    ));
                                }
                                self.beside_coming[h] = Some((order.piece(), global_layer));
                            }
                            if d.behind == 1 && global_layer == 0 && d.half == 0 {
                                self.head_starts += 1;
                                self.last_head_start_chat = prompt(&order, self.board).map(|(p, ..)| p.chat);
                            }
                        }
                        for &(expert, place) in &list {
                            assert!(expert < EXPERTS && place < d.width as usize);
                            for h in halves.clone() {
                                self.bank_pool[place][h] = Some((global_layer, expert));
                            }
                        }
                    }
                    Launch::ExpertsSplitSweep(d) => {
                        let t_idx = (d.layer as usize) % 2;
                        let tag = self.tables[t_idx].tag;
                        if tag != d.layer + 1 {
                            return Err(format!(
                                "error 29 (SplitSweep bad tag) at {:?}, board {} rank {}, layer {}: tag is {tag}, expected {}",
                                order.piece(),
                                self.board,
                                self.rank,
                                d.layer,
                                d.layer + 1
                            ));
                        }
                        let local = (d.layer as usize) - self.layers.start;
                        let dir = &self.directory[local * EXPERTS..(local + 1) * EXPERTS];
                        let table = &self.tables[t_idx];
                        let mut sel = [false; EXPERTS];
                        let mut picked = 0usize;
                        for t in 0..EXPERTS {
                            if dir[t] == -1 && table.at[t] == -1 && picked < 4 {
                                sel[t] = true;
                                picked += 1;
                            }
                        }
                        self.selected = Some(sel);
                    }
                    Launch::ExpertsBankRest(d) => {
                        self.bank_rests += 1;
                        let sel = d.selected.and(self.selected);
                        self.choose(Choice {
                            last: true,
                            piece_no: order.piece(),
                            layer: d.layer,
                            piece: 1,
                            rows: d.rows,
                            first: d.first,
                            routed: d.rows,
                            slots: d.slots,
                            quota: EXPERTS as i32,
                            width: d.width,
                            table: d.table,
                            arrivals: d.arrivals,
                            seed: chunk_seed,
                            processor: sel.as_ref(),
                        })?;
                        self.arrange(order.piece(), d.layer, d.slots, d.width, sel.as_ref())?;
                    }
                    Launch::ExpertsBankGate(d) => {
                        self.beside_coming[0] = None;
                        let plan = self.planned.as_ref().expect("BankGate without BankRest");
                        let list = if d.late == 0 { &plan.present } else { &plan.late };
                        for &(expert, resident, place) in list {
                            if resident {
                                self.check_planes(plan.layer * EXPERTS + expert, place, 0..2, &format!("BankGate {:?}", order.piece()));
                            } else {
                                assert_eq!(
                                    self.bank_pool[place][0],
                                    Some((plan.layer, expert)),
                                    "BankGate(late={}) at {:?}, layer {}, expert {expert}: bank_pool[{place}][Up] has {:?} (Stock expert mistaken for bank quarter?)",
                                    d.late,
                                    order.piece(),
                                    plan.layer,
                                    self.bank_pool[place][0]
                                );
                            }
                        }
                    }
                    Launch::ExpertsBankDown(_) => {
                        self.beside_coming[1] = None;
                        let plan = self.planned.as_ref().expect("BankDown without BankRest");
                        for &(expert, resident, place) in plan.present.iter().chain(&plan.late) {
                            if resident {
                                self.check_planes(plan.layer * EXPERTS + expert, place, 2..4, &format!("BankDown {:?}", order.piece()));
                            } else {
                                assert_eq!(
                                    self.bank_pool[place][1],
                                    Some((plan.layer, expert)),
                                    "BankDown at {:?}, layer {}, expert {expert}: bank_pool[{place}][Down] has {:?} (Stock expert mistaken for bank quarter?)",
                                    order.piece(),
                                    plan.layer,
                                    self.bank_pool[place][1]
                                );
                            }
                        }
                    }
                    Launch::ExpertsBankKeep(d) => {
                        let global_layer = self.global_layer_of_places(d.places)?;
                        let t_idx = global_layer % 2;
                        let sel = d.selected.and(self.selected);
                        if d.half == 0 {
                            let moves = self.keep_choose(global_layer, d.rows as usize, d.slots, chunk_seed, sel.as_ref())?;
                            for &(_, next_id, slot) in &moves {
                                let from = self.tables[t_idx].at[next_id];
                                if from < 0 || from >= d.width {
                                    return Err(format!(
                                        "error 26 (BankKeep Up promote) at {:?}, layer {global_layer}, expert {next_id}: table.at={from} outside 0..{}",
                                        order.piece(),
                                        d.width
                                    ));
                                }
                                assert_eq!(
                                    self.bank_pool[from as usize][0],
                                    Some((global_layer, next_id)),
                                    "BankKeep(Up) at {:?}: bank_pool[{from}][0] missing ({global_layer}, {next_id})",
                                    order.piece()
                                );
                                // Gate and up planes are overwritten now; down planes stay intact for BankDown.
                                let id = (global_layer * EXPERTS + next_id) as u16;
                                self.memory[slot][0] = [Some(id); PIECES];
                                self.memory[slot][1] = [Some(id); PIECES];
                            }
                            self.tables[t_idx].moves = moves;
                        } else {
                            let moves = std::mem::take(&mut self.tables[t_idx].moves);
                            for (_, next_id, slot) in moves {
                                let from = self.tables[t_idx].at[next_id];
                                if from < 0 || from >= d.width {
                                    return Err(format!(
                                        "error 26 (BankKeep Down promote) at {:?}, layer {global_layer}, expert {next_id}: table.at={from}",
                                        order.piece(),
                                    ));
                                }
                                assert_eq!(
                                    self.bank_pool[from as usize][1],
                                    Some((global_layer, next_id)),
                                    "BankKeep(Down) at {:?}: bank_pool[{from}][1] missing ({global_layer}, {next_id})",
                                    order.piece()
                                );
                                let id = (global_layer * EXPERTS + next_id) as u16;
                                self.memory[slot][2] = [Some(id); PIECES];
                                self.memory[slot][3] = [Some(id); PIECES];
                                let (dir, _) = self.dir_of_mut(global_layer)?;
                                dir[next_id] = slot as i32;
                            }
                            self.selected = None;
                            self.planned = None;
                        }
                    }
                    Launch::ExpertsHostSix(d) => {
                        let local = ((d.places.at - self.pool.directory().at) / (EXPERTS as u64 * 4)) as usize;
                        let global = self.layers.start + local;
                        for t in 0..EXPERTS {
                            let w = self.directory[local * EXPERTS + t];
                            if w < -1 || w >= d.slots {
                                return Err(format!("error 26 (HostSix/six.cu) at {:?}, layer {global}: dir[{t}]={w}", order.piece()));
                            }
                            if w >= 0 {
                                self.check_whole(global * EXPERTS + t, w as usize, &format!("HostSix {:?}", order.piece()));
                            }
                        }
                    }
                    Launch::ExpertsPlacedSix(d) => {
                        let local = ((d.places.at - self.pool.directory().at) / (EXPERTS as u64 * 4)) as usize;
                        let global = self.layers.start + local;
                        for t in 0..EXPERTS {
                            let w = self.directory[local * EXPERTS + t];
                            if w < -1 || w >= d.slots {
                                return Err(format!("error 26 (PlacedSix) at {:?}, layer {global}: dir[{t}]={w}", order.piece()));
                            }
                            if w >= 0 {
                                self.check_whole(global * EXPERTS + t, w as usize, &format!("PlacedSix {:?}", order.piece()));
                            }
                        }
                    }
                    Launch::ExpertsPrefetchRead(d) => {
                        let local = ((d.places.at - self.pool.directory().at) / (EXPERTS as u64 * 4)) as usize;
                        let global = self.layers.start + local;
                        for t in 0..EXPERTS {
                            let w = self.directory[local * EXPERTS + t];
                            if w < -1 || w >= d.slots {
                                return Err(format!("error 26 (PrefetchRead) at {:?}, layer {global}: dir[{t}]={w}", order.piece()));
                            }
                            if w >= 0 {
                                self.check_whole(global * EXPERTS + t, w as usize, &format!("PrefetchRead {:?}", order.piece()));
                            }
                        }
                        let moves = self.keep_choose(global, d.rows as usize, d.slots, chunk_seed, None)?;
                        for (_, next_id, slot) in moves {
                            self.memory[slot] = [[Some((global * EXPERTS + next_id) as u16); PIECES]; 4];
                            self.directory[local * EXPERTS + next_id] = slot as i32;
                        }
                    }
                    Launch::ExpertsPlacedRead(d) => {
                        let local = ((d.places.at - self.pool.directory().at) / (EXPERTS as u64 * 4)) as usize;
                        let global = self.layers.start + local;
                        for t in 0..EXPERTS {
                            let w = self.directory[local * EXPERTS + t];
                            if w < -1 || w >= d.slots {
                                return Err(format!("error 26 (PlacedRead) at {:?}, layer {global}: dir[{t}]={w}", order.piece()));
                            }
                            if w >= 0 {
                                self.check_whole(global * EXPERTS + t, w as usize, &format!("PlacedRead {:?}", order.piece()));
                            }
                        }
                    }
                    _ => (),
                }
            }
            let when_end = format!("board {} rank {} {:?} end", self.board, self.rank, order.piece());
            self.check_directory(self.pool.places() as i32, keeper, &when_end)?;
            self.running = false;
            Ok(())
        }

        pub(super) fn run(&mut self, part: &Share, keeper: &Keeper, order: &Order) -> Result<(), String> {
            self.start_order(keeper, order)?;
            self.finish_order(part, keeper)
        }
    }

    pub(super) fn run_two_long_chats(cards: usize) -> Result<(), String> {
        let wishes = Wishes {
            chats: Some(3),
            longest: Some(Pos(524_288)),
            pass: Some(Rows(32_736)),
            ..Wishes::default()
        };
        let mut fit = family_for(cards).fit(33_775_157_248, &wishes).unwrap();
        let keepers = fit.parts.last().unwrap().keepers.clone();
        let exchange: Mail = Vec::from_iter((0..keepers.len() * 22_020_096).map(|_| AtomicU32::new(0))).leak();
        keepers
            .iter()
            .zip(exchange.chunks(22_020_096))
            .for_each(|(keeper, words)| keeper.bind(words).unwrap());

        // Find slot 0's key border closest to 32,721 words on board 0 (the board that has the bank).
        let edge = *keepers[0]
            .places
            .keys
            .iter()
            .filter(|k| k.slot == 0)
            .min_by_key(|k| k.words.abs_diff(32_721))
            .expect("slot 0 has loanable key places");
        // Chat A starts ~200 words before `edge.words` so Stock has rounds to populate lent, bank,
        // and key places before Chat B arrives, and Chat A still crosses `edge.words` during Chat B's group.
        let writer_prompt = edge.words.saturating_sub(200).max(16);
        let reader_prompt = 32_720u32;

        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let mut parts = std::mem::take(&mut fit.parts);
        let mut sim: Vec<SimCard> = parts
            .iter()
            .enumerate()
            .map(|(r, p)| SimCard::new(p, &keepers[r / 4]))
            .collect();

        let text = |n: u32, salt: u32| -> Arc<[Word]> {
            (0..n).map(|i| Word(1000 + (i.wrapping_mul(7919).wrapping_add(salt * 31)) % 100_000)).collect()
        };
        let ask_q = |prompt, most| Ask {
            question: Question { prompt, most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };

        let mut now = Time(0);
        let mut turn = 0u32;
        let writer = desk.arrive(ask_q(text(writer_prompt, 1), 1024), now).unwrap();
        let mut reader = None;
        let mut reader_done = false;
        let mut writer_words_written = 0u32;
        let mut crossed_during_group = false;
        let mut line: VecDeque<Order> = VecDeque::new();

        while !reader_done {
            while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
                for (r, part) in parts.iter_mut().enumerate() {
                    if !order.passes_by(r, cards) {
                        sim[r].letter(part, &order);
                    }
                }
                line.push_back(order);
            }
            let order = line.pop_front().expect("desk stopped before reader finished");
            now = Time(now.0 + if matches!(order, Order::Write { .. }) { 30_000 } else { 90_000 });
            if let Order::Write { rounds, .. } = &order
                && rounds[0].chat == writer
                && reader.is_some()
                && rounds[0].from.0 <= edge.words
                && rounds[0].from.plus(rounds[0].rows).0 > edge.words
            {
                crossed_during_group = true;
            }
            for (board, keeper) in keepers.iter().enumerate() {
                let words = keeper.words().unwrap();
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    if order.passes_by(r, cards) {
                        continue;
                    }
                    sim[r].run(&parts[r], keeper, &order)?;
                }
                // Card 0 publishes what its order left or chose into the board's exchange.
                let first_card = &sim[4 * board];
                match &order {
                    Order::Write { rounds, .. } => {
                        let rows = rounds[0].words.len();
                        let log = &words[room::log(&keeper.layers, order.piece())];
                        for (n, word) in log.iter().enumerate() {
                            let layer = n / 36;
                            let route = n % 36;
                            let expert = if route < 6 * rows {
                                u32::from(routes(order.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                            } else {
                                EXPERTS as u32
                            };
                            word.store(expert | ((order.piece().0 as u32) << 9), Relaxed);
                        }
                    }
                    _ if prompt(&order, board).is_some() => {
                        let [dir, hist] = room::left(&keeper.layers, order.piece()).map(|area| &words[area]);
                        dir.iter()
                            .zip(&first_card.directory)
                            .for_each(|(w, &p)| w.store(p as u32, Relaxed));
                        hist.iter()
                            .zip(&first_card.history)
                            .for_each(|(w, &h)| w.store(h, Relaxed));
                    }
                    _ => (),
                }
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    if order.passes_by(r, cards) {
                        continue;
                    }
                    parts[r].ended(&order).unwrap();
                }
                parts[4 * board].thinks().unwrap();
                // Deliver all offered carrier copies so Stock populates lent, bank, and key places between prompts.
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    loop {
                        sim[r].carries(&mut parts[r], keeper, false)?;
                        if sim[r].copies.is_empty() {
                            break;
                        }
                        sim[r].arrive()?;
                    }
                }
                // All four cards on a board must agree on their directory and bank tags.
                let ref_dir = &sim[4 * board].directory;
                let ref_tags = [sim[4 * board].tables[0].tag, sim[4 * board].tables[1].tag];
                for rank in 1..CARDS {
                    assert_eq!(&sim[4 * board + rank].directory, ref_dir, "board {board} card {rank} directory diverged");
                    assert_eq!(
                        [sim[4 * board + rank].tables[0].tag, sim[4 * board + rank].tables[1].tag],
                        ref_tags,
                        "board {board} card {rank} bank tags diverged"
                    );
                }
            }
            for got in desk.done(order.piece(), answer(&order, &mut turn)) {
                if got.chat == writer {
                    writer_words_written += got.words.len() as u32;
                }
                if Some(got.chat) == reader && got.finish.is_some() {
                    reader_done = true;
                }
            }
            // Wait until Stock has populated both `bank.pool` and `keys` (including `edge.place`),
            // while Chat A is still before `edge.words`, then let Chat B's 32,720-word prompt arrive.
            if reader.is_none()
                && sim[0].carried_to_bank > 0
                && sim[0].carried_to_keys > 0
                && writer_prompt + writer_words_written + 16 >= edge.words
            {
                assert!(
                    writer_prompt + writer_words_written <= edge.words,
                    "writer already crossed {} before reader arrived",
                    edge.words
                );
                reader = Some(desk.arrive(ask_q(text(reader_prompt, 2), 8), now).unwrap());
            }
        }
        assert!(crossed_during_group, "writer never crossed key border {} during reader's group", edge.words);
        assert!(sim[0].bank_chooses > 0 && sim[0].bank_rests >= 20, "bank was not exercised");
        assert!(sim[0].forgets_seen > 0, "forgets never ran during reader's group");
        assert!(sim[0].carried_to_bank > 0 && sim[0].carried_to_keys > 0, "Stock never populated bank/keys");
        Ok(())
    }

    /// Runs a 40,000-word prompt whose client leaves after part 0 (leaving layer 0's head start in
    /// flight on `Beside::queue`), then lets `Board::lend` open `bank.pool` and `Carrier` copy
    /// resident experts into `bank.pool`, followed by a second chat's group.
    /// With `order_bank == false`, fails on the `Beside` vs `Carrier` race in `bank.pool`.
    /// With `order_bank == true` (`runner::bank::BankOrder`), passes cleanly.
    pub(super) fn run_departure_and_carrier(cards: usize, order_bank: bool) -> Result<(usize, usize, usize), String> {
        let wishes = Wishes {
            chats: Some(2),
            longest: Some(Pos(131_072)),
            pass: Some(Rows(32_736)),
            ..Wishes::default()
        };
        let mut fit = family_for(cards).fit(33_775_157_248, &wishes).unwrap();
        let keepers = fit.parts.last().unwrap().keepers.clone();
        let exchange: Mail = Vec::from_iter((0..keepers.len() * 22_020_096).map(|_| AtomicU32::new(0))).leak();
        keepers
            .iter()
            .zip(exchange.chunks(22_020_096))
            .for_each(|(keeper, words)| keeper.bind(words).unwrap());

        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let mut parts = std::mem::take(&mut fit.parts);
        let mut sim: Vec<SimCard> = parts
            .iter()
            .enumerate()
            .map(|(r, p)| SimCard::with_ordering(p, &keepers[r / 4], order_bank))
            .collect();

        let text = |n: u32, salt: u32| -> Arc<[Word]> {
            (0..n).map(|i| Word(1000 + (i.wrapping_mul(7919).wrapping_add(salt * 31)) % 100_000)).collect()
        };
        let ask_q = |prompt, most| Ask {
            question: Question { prompt, most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };

        let mut now = Time(0);
        let mut turn = 0u32;
        let writer = desk.arrive(ask_q(text(64, 1), 20_000), now).unwrap();
        let mut leaver = None;
        let mut left = false;
        let mut second = None;
        let mut second_done = false;
        let mut writer_rounds = 0usize;
        let mut line: VecDeque<Order> = VecDeque::new();

        while !second_done {
            while line.len() < AHEAD {
                let Some(Command::Pass(order)) = desk.next_pipeline(now) else { break };
                for (r, part) in parts.iter_mut().enumerate() {
                    if !order.passes_by(r, cards) {
                        sim[r].letter(part, &order);
                    }
                }
                if let Some(chat) = leaver
                    && !left
                    && prompt(&order, 0).is_some_and(|(p, ..)| p.chat == chat)
                {
                    assert!(desk.leave(chat));
                    left = true;
                }
                line.push_back(order);
            }
            let order = line.pop_front().expect("desk stopped before scenario completed");
            now = Time(now.0 + if matches!(order, Order::Write { .. }) { 30_000 } else { 90_000 });
            if let Order::Write { rounds, .. } = &order
                && rounds[0].chat == writer
            {
                writer_rounds += 1;
            }
            for (board, keeper) in keepers.iter().enumerate() {
                let words = keeper.words().unwrap();
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    if order.passes_by(r, cards) {
                        continue;
                    }
                    sim[r].run(&parts[r], keeper, &order)?;
                }
                let first_card = &sim[4 * board];
                match &order {
                    Order::Write { rounds, .. } => {
                        let rows = rounds[0].words.len();
                        let log = &words[room::log(&keeper.layers, order.piece())];
                        for (n, word) in log.iter().enumerate() {
                            let layer = n / 36;
                            let route = n % 36;
                            let expert = if route < 6 * rows {
                                u32::from(routes(order.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                            } else {
                                EXPERTS as u32
                            };
                            word.store(expert | ((order.piece().0 as u32) << 9), Relaxed);
                        }
                    }
                    _ if prompt(&order, board).is_some() => {
                        let [dir, hist] = room::left(&keeper.layers, order.piece()).map(|area| &words[area]);
                        dir.iter().zip(&first_card.directory).for_each(|(w, &p)| w.store(p as u32, Relaxed));
                        hist.iter().zip(&first_card.history).for_each(|(w, &h)| w.store(h, Relaxed));
                    }
                    _ => (),
                }
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    if order.passes_by(r, cards) {
                        continue;
                    }
                    parts[r].ended(&order).unwrap();
                }
                parts[4 * board].thinks().unwrap();
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    loop {
                        sim[r].carries(&mut parts[r], keeper, false)?;
                        if sim[r].copies.is_empty() {
                            break;
                        }
                        sim[r].arrive()?;
                    }
                }
            }
            for got in desk.done(order.piece(), answer(&order, &mut turn)) {
                if Some(got.chat) == second && got.finish.is_some() {
                    second_done = true;
                }
            }
            if leaver.is_none() && writer_rounds >= 16 {
                leaver = Some(desk.arrive(ask_q(text(40_000, 2), 8), now).unwrap());
            }
            if second.is_none() && left && sim[0].head_starts > 0 && sim[0].carried_to_bank > 0 && sim[0].carrier_waited_beside >= 2 {
                second = Some(desk.arrive(ask_q(text(20_000, 3), 4), now).unwrap());
            }
        }
        Ok((sim[0].head_starts, sim[0].carrier_waited_beside, sim[0].carried_to_bank))
    }

    /// Runs a 40,000-word prompt whose client leaves after part 0 while another chat's group
    /// (`next_words`: 20,000 for a large group or 10,000 for a small 3-piece group) arrives in time
    /// to open BEFORE `Board::lend` reopens `bank.pool`, with a writer running rounds in between.
    /// Verifies that `opens && ours == true` across two different chats stays valid in `bank.cuh`.
    pub(super) fn run_other_chat_opens_and_ours(cards: usize, next_words: u32) -> Result<(usize, usize), String> {
        let wishes = Wishes {
            chats: Some(3),
            longest: Some(Pos(131_072)),
            pass: Some(Rows(32_736)),
            ..Wishes::default()
        };
        let mut fit = family_for(cards).fit(33_775_157_248, &wishes).unwrap();
        let keepers = fit.parts.last().unwrap().keepers.clone();
        let exchange: Mail = Vec::from_iter((0..keepers.len() * 22_020_096).map(|_| AtomicU32::new(0))).leak();
        keepers
            .iter()
            .zip(exchange.chunks(22_020_096))
            .for_each(|(keeper, words)| keeper.bind(words).unwrap());

        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let mut parts = std::mem::take(&mut fit.parts);
        let mut sim: Vec<SimCard> = parts
            .iter()
            .enumerate()
            .map(|(r, p)| SimCard::new(p, &keepers[r / 4]))
            .collect();

        let text = |n: u32, salt: u32| -> Arc<[Word]> {
            (0..n).map(|i| Word(1000 + (i.wrapping_mul(7919).wrapping_add(salt * 31)) % 100_000)).collect()
        };
        let ask_q = |prompt, most| Ask {
            question: Question { prompt, most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };

        let mut now = Time(0);
        let mut turn = 0u32;
        let _writer = desk.arrive(ask_q(text(64, 1), 20_000), now).unwrap();
        let leaver = desk.arrive(ask_q(text(40_000, 2), 8), now).unwrap();
        let mut left = false;
        let mut other = None;
        let mut other_done = false;
        let mut leaver_parts = 0usize;
        let mut line: VecDeque<Order> = VecDeque::new();

        while !other_done {
            while line.len() < AHEAD {
                let Some(Command::Pass(order)) = desk.next_pipeline(now) else { break };
                for (r, part) in parts.iter_mut().enumerate() {
                    if !order.passes_by(r, cards) {
                        sim[r].letter(part, &order);
                    }
                }
                if prompt(&order, 0).is_some_and(|(p, ..)| p.chat == leaver) {
                    leaver_parts += 1;
                    if !left {
                        assert!(desk.leave(leaver));
                        left = true;
                    }
                    // Arrive the second reader late in Group 1 so its opening letter enters `AHEAD`
                    // before `leaver`'s `Turn::Over`/`Turn::Send` can reopen `bank.pool`.
                    if other.is_none() && leaver_parts >= 110 {
                        other = Some(desk.arrive(ask_q(text(next_words, 3), 4), now).unwrap());
                    }
                }
                line.push_back(order);
            }
            let order = line.pop_front().expect("desk stopped before second chat finished");
            now = Time(now.0 + if matches!(order, Order::Write { .. }) { 30_000 } else { 90_000 });
            for (board, keeper) in keepers.iter().enumerate() {
                let words = keeper.words().unwrap();
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    if order.passes_by(r, cards) {
                        continue;
                    }
                    sim[r].run(&parts[r], keeper, &order)?;
                }
                let first_card = &sim[4 * board];
                match &order {
                    Order::Write { rounds, .. } => {
                        let rows = rounds[0].words.len();
                        let log = &words[room::log(&keeper.layers, order.piece())];
                        for (n, word) in log.iter().enumerate() {
                            let layer = n / 36;
                            let route = n % 36;
                            let expert = if route < 6 * rows {
                                u32::from(routes(order.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                            } else {
                                EXPERTS as u32
                            };
                            word.store(expert | ((order.piece().0 as u32) << 9), Relaxed);
                        }
                    }
                    _ if prompt(&order, board).is_some() => {
                        let [dir, hist] = room::left(&keeper.layers, order.piece()).map(|area| &words[area]);
                        dir.iter().zip(&first_card.directory).for_each(|(w, &p)| w.store(p as u32, Relaxed));
                        hist.iter().zip(&first_card.history).for_each(|(w, &h)| w.store(h, Relaxed));
                    }
                    _ => (),
                }
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    if order.passes_by(r, cards) {
                        continue;
                    }
                    parts[r].ended(&order).unwrap();
                }
                parts[4 * board].thinks().unwrap();
                for rank in 0..CARDS {
                    let r = 4 * board + rank;
                    loop {
                        sim[r].carries(&mut parts[r], keeper, false)?;
                        if sim[r].copies.is_empty() {
                            break;
                        }
                        sim[r].arrive()?;
                    }
                }
            }
            for got in desk.done(order.piece(), answer(&order, &mut turn)) {
                if Some(got.chat) == other && got.finish.is_some() {
                    other_done = true;
                }
            }
        }
        Ok((sim[0].head_starts, sim[0].reused_other_chat))
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() >> 11) as usize % n
        }
        fn range(&mut self, lo: u32, hi: u32) -> u32 {
            lo + self.below((hi - lo + 1) as usize) as u32
        }
    }

    /// Runs a solo 128K prompt (131,072 words = 4 groups of 8 pieces, 3 group boundaries) on four
    /// cards and verifies that all three layer-0 head starts (`Group::follows(19)`) are reused by the
    /// following group (`opens && ours == true`) instead of being zeroed and re-fetched.
    pub(super) fn run_solo_128k_head_starts() -> Result<(usize, usize), String> {
        let wishes = Wishes {
            chats: Some(1),
            longest: Some(Pos(524_288)),
            pass: Some(Rows(32_736)),
            ..Wishes::default()
        };
        let mut fit = family_for(4).fit(33_775_157_248, &wishes).unwrap();
        let keepers = fit.parts.last().unwrap().keepers.clone();
        let exchange: Mail = Vec::from_iter((0..22_020_096).map(|_| AtomicU32::new(0))).leak();
        keepers[0].bind(exchange).unwrap();
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let mut parts = std::mem::take(&mut fit.parts);
        let mut sim: Vec<SimCard> = parts.iter().map(|p| SimCard::new(p, &keepers[0])).collect();
        let prompt_words: Arc<[Word]> = (0..131_072u32).map(|i| Word(1000 + (i.wrapping_mul(7919)) % 100_000)).collect();
        let ask = Ask {
            question: Question { prompt: prompt_words, most: Rows(1), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };
        let mut now = Time(0);
        let mut turn = 0u32;
        desk.arrive(ask, now).unwrap();
        while !desk.is_idle() {
            // Four-card engine calls `next_command` (`overlap == false`, stages == 1): one order in flight at a time.
            let Some(Command::Pass(order)) = desk.next_command(now) else { panic!("solo 128K desk stalled") };
            for (r, part) in parts.iter_mut().enumerate() {
                sim[r].letter(part, &order);
            }
            for r in 0..4 {
                sim[r].run(&parts[r], &keepers[0], &order)?;
            }
            if prompt(&order, 0).is_some() {
                let words = keepers[0].words().unwrap();
                let [dir, hist] = room::left(&keepers[0].layers, order.piece()).map(|area| &words[area]);
                dir.iter().zip(&sim[0].directory).for_each(|(w, &p)| w.store(p as u32, Relaxed));
                hist.iter().zip(&sim[0].history).for_each(|(w, &h)| w.store(h, Relaxed));
            }
            for part in &mut parts {
                part.ended(&order).unwrap();
            }
            parts[0].thinks().unwrap();
            for r in 0..4 {
                sim[r].carries(&mut parts[r], &keepers[0], false)?;
            }
            let _ = desk.done(order.piece(), answer(&order, &mut turn));
            now = Time(now.0 + 90_000);
        }
        Ok((sim[0].head_starts, sim[0].reused_same_chat))
    }

    pub(super) fn hunt(seed: u64, cards: usize, chats: u8, target_orders: usize, pictures: bool) -> Result<(), String> {
        use crate::processor::service::clock;
        use std::collections::{BTreeMap, BTreeSet};

        let longest = if pictures { 131_072 } else { 524_288 };
        let wishes = Wishes {
            chats: Some(chats),
            longest: Some(Pos(longest)),
            pass: Some(Rows(32_736)),
            ..Wishes::default()
        };
        let family = if pictures { family_for(cards).planning_pictures() } else { family_for(cards) };
        let mut fit = family.fit(33_775_157_248, &wishes).unwrap();
        let keepers = fit.parts.last().unwrap().keepers.clone();
        let exchange: Mail = Vec::from_iter((0..keepers.len() * 22_020_096).map(|_| AtomicU32::new(0))).leak();
        keepers
            .iter()
            .zip(exchange.chunks(22_020_096))
            .for_each(|(keeper, words)| keeper.bind(words).unwrap());

        let mut borders: Vec<u32> = keepers
            .iter()
            .flat_map(|k| k.places.keys.iter().map(|b| b.words))
            .filter(|&w| (16..=65_536).contains(&w))
            .collect();
        borders.sort_unstable();
        borders.dedup();
        let all_slot_borders: usize = keepers
            .iter()
            .map(|k| k.places.keys.iter().filter(|b| (16..=65_536).contains(&b.words)).count())
            .sum();

        let album = pictures.then(|| {
            use crate::sight::tests::picture;
            [picture(1, 31, 31), picture(2, 13, 13), picture(3, 17, 25), picture(4, 14, 42)]
        });

        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let mut parts = std::mem::take(&mut fit.parts);
        let mut sim: Vec<SimCard> = parts
            .iter()
            .enumerate()
            .map(|(r, p)| SimCard::new(p, &keepers[r / 4]))
            .collect();

        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xa076_1d64_78bd_642f);
        let mut now = Time(0);
        let mut turn = 0u32;
        let mut salt = 1u32;

        let mut active: BTreeMap<desk::ChatNo, Vec<Word>> = BTreeMap::new();
        let mut completed: Vec<Vec<Word>> = vec![];
        let mut orders_total = 0usize;
        let mut writes = 0usize;
        let mut short_prompts = 0usize;
        let mut groups = 0usize;
        let mut multi_groups = 0usize;
        let mut sees = 0usize;
        let mut departures = 0usize;
        let mut follow_ups = 0usize;
        let mut prompts_over_64k = 0usize;
        let mut loan_orders = 0usize;
        let mut borders_crossed_total = 0usize;
        let mut borders_crossed_set: BTreeSet<(usize, u16, u32)> = BTreeSet::new();

        let max_prompt = 131_072u32.min(longest - 1_024);
        let mut border_cursor = 0usize;
        let make_ask = |rng: &mut Rng, completed: &[Vec<Word>], salt: &mut u32, follow_ups: &mut usize, border_cursor: &mut usize| -> (Ask, Vec<Word>) {
            *salt = salt.wrapping_add(1);
            let s = *salt;
            let gen_words = |n: u32, base_salt: u32| -> Vec<Word> {
                (0..n).map(|i| Word(1000 + (i.wrapping_mul(7919).wrapping_add(base_salt.wrapping_mul(104_729))) % 100_000)).collect()
            };
            let target_len = match rng.below(100) {
                0..32 if !borders.is_empty() => {
                    // Cycle through every key border in 1..=65,536 so answers cross every one of them.
                    let b = borders[*border_cursor % borders.len()];
                    *border_cursor += 1;
                    b.saturating_sub(rng.range(4, 32)).max(1)
                }
                32..38 => rng.range(1, 6),
                38..44 => rng.range(7, 64),
                44..52 => rng.range(65, 767),
                52..58 => rng.range(768, 4_092),
                58..64 => rng.range(4_093, 12_788),
                64..70 => rng.range(12_789, 33_251),
                70..78 => rng.range(33_252, 65_536),
                // Many prompts above 64K (up to 128K) so Group::follows(19) head starts run repeatedly.
                _ => rng.range(65_537, max_prompt),
            };
            let mut prompt_vec = if !completed.is_empty() && rng.below(100) < 34 {
                *follow_ups += 1;
                let base = &completed[rng.below(completed.len())];
                let keep = if rng.below(3) == 0 {
                    rng.range(1, (base.len() as u32).clamp(1, max_prompt - 1)) as usize
                } else {
                    base.len().min((max_prompt - 1) as usize)
                };
                let mut v = base[..keep].to_vec();
                let extra = match rng.below(6) {
                    0 if !borders.is_empty() => {
                        let next_b = borders.iter().copied().find(|&b| b > v.len() as u32 + 4);
                        match next_b {
                            Some(b) => (b - v.len() as u32).saturating_sub(rng.range(2, 24)).max(1),
                            None => rng.range(1, 64),
                        }
                    }
                    1 => rng.range(1, 64),
                    2 => rng.range(65, 1_500),
                    3 => rng.range(1_501, 14_000),
                    4 => rng.range(14_001, 40_000),
                    _ => rng.range(40_001, 75_000),
                };
                let cap_extra = max_prompt.saturating_sub(v.len() as u32).max(1);
                v.extend(gen_words(extra.min(cap_extra).max(1), s));
                v
            } else {
                gen_words(target_len, s)
            };
            let mut more = None;
            if let Some(album) = &album
                && prompt_vec.len() >= 1_200
                && rng.below(5) == 0
            {
                let pic = &album[rng.below(album.len())];
                let cells = pic.picture.cells();
                if prompt_vec.len() > cells + 20 {
                    let at = rng.range(8, (prompt_vec.len() - cells - 8) as u32) as usize;
                    prompt_vec.splice(at..at + cells, pic.words());
                    more = desk::More::with_pictures(None, vec![pic.clone()]);
                }
            }
            let near_border = borders.iter().any(|&b| b >= prompt_vec.len() as u32 && b <= prompt_vec.len() as u32 + 64);
            let most = if near_border {
                rng.range(60, 180)
            } else {
                match rng.below(4) {
                    0 => rng.range(1, 16),
                    1 => rng.range(17, 96),
                    2 => rng.range(97, 320),
                    _ => rng.range(1, 64),
                }
            };
            let ask = Ask {
                question: Question {
                    prompt: prompt_vec.clone().into(),
                    most: Rows(most),
                    ends: [].into(),
                    draw: Draw::Greedy,
                    more,
                },
                alone: false,
                every_row: false,
            };
            (ask, prompt_vec)
        };

        let poll_runner = |r: usize,
                           queues: &mut [CardQueues],
                           parts: &mut [Share],
                           gpu_done: &[usize],
                           ended: &mut [usize],
                           orders_total: usize,
                           rng: Option<&mut Rng>|
         -> Result<(), String> {
            poll_runner_queues(seed, cards, r, queues, parts, gpu_done, ended, orders_total, rng)
        };

        let mut in_flight: VecDeque<Order> = VecDeque::new();
        let mut all_orders: Vec<Order> = vec![];
        let mut queues: Vec<CardQueues> = (0..cards).map(|_| CardQueues::default()).collect();
        let mut begun = vec![0usize; cards];
        let mut gpu_started = vec![0usize; cards];
        let mut gpu_done = vec![0usize; cards];
        let mut ended = vec![0usize; cards];
        let mut log_written = vec![false; keepers.len()];
        let mut idle_drain = false;
        let mut solo_hold = 0usize;

        while orders_total < target_orders {
            if idle_drain && desk.is_idle() && in_flight.is_empty() {
                idle_drain = false;
                for (r, card) in sim.iter().enumerate() {
                    // An orphaned head start (client left mid-group) may still be in flight on Beside,
                    // provided `BankOrder` still tracks it as `Writer::Beside` so Carrier will wait on it.
                    let order = card.bank_order.expect("bank_order enabled in hunt");
                    for (h, coming) in card.beside_coming.iter().enumerate() {
                        if coming.is_some() && order.writer(h) != runner::bank::Writer::Beside {
                            return Err(format!(
                                "seed {seed}, {cards} cards: desk idle after {orders_total} orders, rank {r} half {h} has un-tracked Beside copy {coming:?}"
                            ));
                        }
                    }
                    if !card.refill_queue.is_empty()
                        || card.refill_state != RefillState::Free
                        || card.loaned_places.iter().any(|&x| x)
                    {
                        return Err(format!(
                            "seed {seed}, {cards} cards: desk idle after {orders_total} orders, rank {r} still holds loan/refill state {:?}",
                            card.refill_state
                        ));
                    }
                }
            }
            if !idle_drain {
                if cards == 8 && active.is_empty() && rng.below(10) < 7 {
                    // Admit one long prompt alone so paired loans open repeatedly, then let random traffic join after `solo_hold` orders.
                    salt = salt.wrapping_add(1);
                    let s = salt;
                    let len = rng.range(65_537, max_prompt);
                    let words: Vec<Word> = (0..len)
                        .map(|i| Word(1000 + (i.wrapping_mul(7919).wrapping_add(s.wrapping_mul(104_729))) % 100_000))
                        .collect();
                    let ask = Ask {
                        question: Question {
                            prompt: words.clone().into(),
                            most: Rows(rng.range(1, 32)),
                            ends: [].into(),
                            draw: Draw::Greedy,
                            more: None,
                        },
                        alone: false,
                        every_row: false,
                    };
                    if let Ok(chat) = desk.arrive(ask, now) {
                        prompts_over_64k += 1;
                        active.insert(chat, words);
                        solo_hold = rng.range(1, 250) as usize;
                    }
                }
                if solo_hold == 0 {
                    let want = if rng.below(15) == 0 { usize::from(chats) + 1 } else { usize::from(chats) };
                    while active.len() < want {
                        let (ask, words) = make_ask(&mut rng, &completed, &mut salt, &mut follow_ups, &mut border_cursor);
                        match desk.arrive(ask, now) {
                            Ok(chat) => {
                                if words.len() > 65_536 {
                                    prompts_over_64k += 1;
                                }
                                active.insert(chat, words);
                            }
                            Err(_) => break,
                        }
                    }
                } else {
                    solo_hold -= 1;
                }
                let drain_every = if cards == 8 { 400 } else { 800 };
                if orders_total > 0 && orders_total.is_multiple_of(drain_every) && rng.below(2) == 0 {
                    idle_drain = true;
                    solo_hold = 0;
                }
            }

            while in_flight.len() < AHEAD {
                let Some(Command::Pass(order)) = desk.next_pipeline(now) else { break };
                if cards == 8 && crate::read::sweep::Loan::of(&order, 1).is_some() {
                    loan_orders += 1;
                }
                match &order {
                    Order::Write { rounds, .. } => {
                        writes += 1;
                        let r = &rounds[0];
                        for (board, keeper) in keepers.iter().enumerate() {
                            for b in &keeper.places.keys {
                                if b.slot == usize::from(r.slot.0) && r.from.0 <= b.words && r.from.plus(r.rows).0 > b.words {
                                    borders_crossed_total += 1;
                                    borders_crossed_set.insert((board, b.place, b.words));
                                }
                            }
                        }
                    }
                    Order::See { .. } => sees += 1,
                    _ => {
                        if let Some((p, first, ..)) = prompt(&order, 0)
                            && first == 0
                        {
                            if crate::read::sweep::Group::is(p) {
                                groups += 1;
                                if p.words.len() - p.from.plus(p.rows).0 as usize > 3 * 4092 {
                                    multi_groups += 1;
                                }
                            } else {
                                short_prompts += 1;
                            }
                        }
                    }
                }
                all_orders.push(order.clone());
                in_flight.push_back(order);
            }

            if in_flight.is_empty() {
                if active.is_empty() {
                    idle_drain = false;
                    continue;
                }
                return Err(format!("seed {seed}: desk stalled with {} active chats", active.len()));
            }

            let oldest_idx = all_orders.len() - in_flight.len();
            while ended.iter().any(|&e| e <= oldest_idx) {
                let r = rng.below(cards);
                let board = r / 4;
                let rank = r % 4;
                let keeper = &keepers[board];
                let words = keeper.words().unwrap();
                match rng.below(23) {
                    0..3 if begun[r] < all_orders.len() => {
                        let o = &all_orders[begun[r]];
                        if !o.passes_by(r, cards) {
                            sim[r].letter(&mut parts[r], o);
                        }
                        queues[r].push(begun[r], o, cards, r);
                        begun[r] += 1;
                    }
                    3..6 if !sim[r].running && gpu_started[r] < begun[r] => {
                        let o = &all_orders[gpu_started[r]];
                        if !o.passes_by(r, cards) {
                            sim[r].start_order(keeper, o)?;
                            if rank == 0 {
                                log_written[board] = false;
                            }
                            gpu_started[r] += 1;
                        } else {
                            gpu_started[r] += 1;
                            gpu_done[r] += 1;
                        }
                    }
                    6..8 if sim[r].running && rank == 0 && !log_written[board] => {
                        let o = &all_orders[gpu_done[r]];
                        if let Order::Write { rounds, .. } = o {
                            let rows = rounds[0].words.len();
                            let log = &words[room::log(&keeper.layers, o.piece())];
                            for (n, word) in log.iter().enumerate() {
                                let layer = n / 36;
                                let route = n % 36;
                                let expert = if route < 6 * rows {
                                    u32::from(routes(o.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                                } else {
                                    EXPERTS as u32
                                };
                                word.store(expert | ((o.piece().0 as u32) << 9), Relaxed);
                            }
                            log_written[board] = true;
                            parts[r].thinks().unwrap();
                        }
                    }
                    8..11 if sim[r].running => {
                        let idx = gpu_done[r];
                        let o = &all_orders[idx];
                        sim[r].finish_order(&parts[r], keeper)?;
                        if rank == 0 {
                            match o {
                                Order::Write { rounds, .. } if !log_written[board] => {
                                    let rows = rounds[0].words.len();
                                    let log = &words[room::log(&keeper.layers, o.piece())];
                                    for (n, word) in log.iter().enumerate() {
                                        let layer = n / 36;
                                        let route = n % 36;
                                        let expert = if route < 6 * rows {
                                            u32::from(routes(o.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                                        } else {
                                            EXPERTS as u32
                                        };
                                        word.store(expert | ((o.piece().0 as u32) << 9), Relaxed);
                                    }
                                    log_written[board] = true;
                                }
                                _ if prompt(o, board).is_some() && !crate::read::sweep::Turn::of(&parts[r].m, o).is_idle_split() => {
                                    let [dir, hist] = room::left(&keeper.layers, o.piece()).map(|area| &words[area]);
                                    dir.iter().zip(&sim[r].directory).for_each(|(w, &p)| w.store(p as u32, Relaxed));
                                    hist.iter().zip(&sim[r].history).for_each(|(w, &h)| w.store(h, Relaxed));
                                }
                                _ => (),
                            }
                        }
                        queues[r].complete_gpu(idx, Some(&mut rng));
                        gpu_done[r] += 1;
                    }
                    11..13 => {
                        queues[r].advance_back_gpu(&mut rng);
                    }
                    13..17 => {
                        poll_runner(r, &mut queues, &mut parts, &gpu_done, &mut ended, orders_total, Some(&mut rng))?;
                        if rng.below(2) == 0 {
                            parts[r].thinks().unwrap();
                        }
                    }
                    17..19 => {
                        let between = queues[r].line.is_empty() && !sim[r].running && rng.below(3) == 0;
                        let before = sim[r].copies.len();
                        sim[r].carries(&mut parts[r], keeper, between)?;
                        if between {
                            assert_eq!(sim[r].copies.len(), before, "copy began between rounds");
                        }
                    }
                    19 => {
                        // Large bursts let Stock reach deep into lent places (including bank.pool and keys) between prompts.
                        let burst = if rng.below(2) == 0 { 1200 } else { 1 + rng.below(80) };
                        for _ in 0..burst {
                            sim[r].arrive()?;
                            sim[r].carries(&mut parts[r], keeper, false)?;
                            if sim[r].copies.is_empty() {
                                break;
                            }
                        }
                    }
                    20..22 => {
                        sim[r].step_refill()?;
                    }
                    _ => {
                        let (busy, dt) = [(false, -900_000_000i32), (true, 900_000_000), (true, 0)][rng.below(3)];
                        words[room::LINK].store(Link::said(busy, clock().wrapping_add_signed(dt)), Release);
                    }
                }
            }

            let done_order = in_flight.pop_front().unwrap();
            orders_total += 1;
            now = Time(now.0 + if matches!(done_order, Order::Write { .. }) { 30_000 } else { 90_000 });

            for (board, keeper) in keepers.iter().enumerate() {
                if (0..CARDS).all(|k| gpu_done[4 * board + k] == gpu_started[4 * board + k] && gpu_done[4 * board + k] == gpu_done[4 * board]) {
                    let ref_dir = &sim[4 * board].directory;
                    let ref_tags = [sim[4 * board].tables[0].tag, sim[4 * board].tables[1].tag];
                    for rank in 1..CARDS {
                        let r = 4 * board + rank;
                        if &sim[r].directory != ref_dir {
                            return Err(format!("seed {seed}, {cards} cards, {:?}: board {board} card {rank} directory diverged", done_order.piece()));
                        }
                        if [sim[r].tables[0].tag, sim[r].tables[1].tag] != ref_tags {
                            return Err(format!("seed {seed}, {cards} cards, {:?}: board {board} card {rank} bank tags diverged", done_order.piece()));
                        }
                    }
                    if (0..CARDS).all(|k| begun[4 * board + k] == ended[4 * board + k] && gpu_done[4 * board + k] == ended[4 * board + k]) {
                        let b = keeper.lock().unwrap();
                        if b.account == Account::Host
                            && b.line.is_empty()
                            && b.version == b.stock.version()
                            && b.known == b.stock.directory()
                            && sim[4 * board].directory != b.stock.directory()
                        {
                            return Err(format!("seed {seed}, {cards} cards, {:?}: board {board} host stock directory diverged from card", done_order.piece()));
                        }
                    }
                }
            }

            for got in desk.done(done_order.piece(), answer(&done_order, &mut turn)) {
                if let Some(words) = active.get_mut(&got.chat) {
                    words.extend(&got.words);
                }
                if got.finish.is_some()
                    && let Some(words) = active.remove(&got.chat)
                    && words.len() >= 2
                    && !crate::sight::any(&words)
                {
                    if completed.len() >= 16 {
                        completed.remove(0);
                    }
                    completed.push(words);
                }
            }

            if !active.is_empty() && rng.below(350) == 0 {
                let idx = rng.below(active.len());
                let chat = *active.keys().nth(idx).unwrap();
                if desk.leave(chat) {
                    active.remove(&chat);
                    departures += 1;
                }
            }
        }

        for chat in active.keys().copied().collect::<Vec<_>>() {
            let _ = desk.leave(chat);
        }
        while !desk.is_idle() || !in_flight.is_empty() {
            while in_flight.len() < AHEAD {
                let Some(Command::Pass(order)) = desk.next_pipeline(now) else { break };
                if cards == 8 && crate::read::sweep::Loan::of(&order, 1).is_some() {
                    loan_orders += 1;
                }
                all_orders.push(order.clone());
                in_flight.push_back(order);
            }
            if in_flight.is_empty() {
                break;
            }
            let oldest_idx = all_orders.len() - in_flight.len();
            while ended.iter().any(|&e| e <= oldest_idx) {
                for r in 0..cards {
                    let board = r / 4;
                    let rank = r % 4;
                    let keeper = &keepers[board];
                    let words = keeper.words().unwrap();
                    if begun[r] < all_orders.len() {
                        let o = &all_orders[begun[r]];
                        if !o.passes_by(r, cards) {
                            sim[r].letter(&mut parts[r], o);
                        }
                        queues[r].push(begun[r], o, cards, r);
                        begun[r] += 1;
                    }
                    if !sim[r].running && gpu_started[r] < begun[r] {
                        let o = &all_orders[gpu_started[r]];
                        if !o.passes_by(r, cards) {
                            sim[r].start_order(keeper, o)?;
                            gpu_started[r] += 1;
                        } else {
                            gpu_started[r] += 1;
                            gpu_done[r] += 1;
                        }
                    }
                    if sim[r].running {
                        let idx = gpu_done[r];
                        let o = &all_orders[idx];
                        sim[r].finish_order(&parts[r], keeper)?;
                        if rank == 0 {
                            match o {
                                Order::Write { rounds, .. } => {
                                    let rows = rounds[0].words.len();
                                    let log = &words[room::log(&keeper.layers, o.piece())];
                                    for (n, word) in log.iter().enumerate() {
                                        let layer = n / 36;
                                        let route = n % 36;
                                        let expert = if route < 6 * rows {
                                            u32::from(routes(o.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                                        } else {
                                            EXPERTS as u32
                                        };
                                        word.store(expert | ((o.piece().0 as u32) << 9), Relaxed);
                                    }
                                }
                                _ if prompt(o, board).is_some() && !crate::read::sweep::Turn::of(&parts[r].m, o).is_idle_split() => {
                                    let [dir, hist] = room::left(&keeper.layers, o.piece()).map(|area| &words[area]);
                                    dir.iter().zip(&sim[r].directory).for_each(|(w, &p)| w.store(p as u32, Relaxed));
                                    hist.iter().zip(&sim[r].history).for_each(|(w, &h)| w.store(h, Relaxed));
                                }
                                _ => (),
                            }
                        }
                        queues[r].complete_gpu(idx, None);
                        gpu_done[r] += 1;
                    }
                    sim[r].step_refill()?;
                    poll_runner(r, &mut queues, &mut parts, &gpu_done, &mut ended, orders_total, None)?;
                    parts[r].thinks().unwrap();
                    sim[r].carries(&mut parts[r], keeper, false)?;
                    sim[r].arrive()?;
                }
            }
            let done_order = in_flight.pop_front().unwrap();
            orders_total += 1;
            now = Time(now.0 + 90_000);
            let _ = desk.done(done_order.piece(), answer(&done_order, &mut turn));
        }

        for (r, card) in sim.iter_mut().enumerate() {
            // Every copy still in flight at clean server stop must still be tracked by `BankOrder`,
            // and is drained by `Bank::drain` / `Card::finish`.
            let order = card.bank_order.expect("bank_order enabled in hunt");
            for (h, coming) in card.beside_coming.iter().enumerate() {
                if coming.is_some() && order.writer(h) != runner::bank::Writer::Beside {
                    return Err(format!(
                        "seed {seed}, {cards} cards: after drain ({orders_total} orders), rank {r} half {h} has un-tracked Beside copy {coming:?}"
                    ));
                }
            }
            card.beside_coming = [None; 2];
            while !card.refill_queue.is_empty() {
                card.step_refill()?;
            }
            if card.refill_state != RefillState::Free || card.loaned_places.iter().any(|&x| x) {
                return Err(format!(
                    "seed {seed}, {cards} cards: after drain ({orders_total} orders), rank {r} still holds loan/refill state {:?}",
                    card.refill_state
                ));
            }
            if card.loans_opened != card.loans_closed {
                return Err(format!(
                    "seed {seed}, {cards} cards: rank {r} opened {} loans but closed {}",
                    card.loans_opened, card.loans_closed
                ));
            }
            while !card.copies.is_empty() {
                card.arrive()?;
            }
        }

        let held_main: usize = queues.iter().map(|q| q.held_back_by_main).sum();
        let held_back: usize = queues.iter().map(|q| q.held_back_by_back).sum();
        let delayed_main: usize = queues.iter().map(|q| q.delayed_main_reads).sum();
        let delayed_back: usize = queues.iter().map(|q| q.delayed_back_reads).sum();
        let loans_opened = sim.get(4).map_or(0, |c| c.loans_opened);
        let loans_closed = sim.get(4).map_or(0, |c| c.loans_closed);
        eprintln!(
            "HUNT OK seed={seed} cards={cards} chats={chats} pic={pictures} orders={orders_total} loan_orders={loan_orders} loans={loans_opened}/{loans_closed} writes={writes} short={short_prompts} groups={groups} multi_groups={multi_groups} over_64k={prompts_over_64k} head_starts={} reused_same={} reused_other={} carrier_waits={} held_main={held_main} held_back={held_back} delayed_main={delayed_main} delayed_back={delayed_back} sees={sees} leaves={departures} follow_ups={follow_ups} border_crossings={borders_crossed_total} ({}/{all_slot_borders} distinct) forgets={} (zeroed_bank={}) tag_zeros={} bank_chooses={} bank_rests={} to_bank={} to_keys={}",
            sim[0].head_starts,
            sim[0].reused_same_chat,
            sim[0].reused_other_chat,
            sim[0].carrier_waited_beside,
            borders_crossed_set.len(),
            sim[0].forgets_seen,
            sim[0].forgets_zeroed_bank,
            sim[0].tag_zeros,
            sim[0].bank_chooses,
            sim[0].bank_rests,
            sim[0].carried_to_bank,
            sim[0].carried_to_keys,
        );
        Ok(())
    }

    /// Randomized 8-card paired-read cancellation hunt: repeatedly warms carrier moves into lent
    /// places, opens paired loans, and cancels chats while a group is on X, on both boards, or
    /// draining alone on P (`work = [None, Some(Group)]`).
    pub(super) fn hunt_paired_cancellations(seed: u64, target_orders: usize) -> Result<(), String> {
        let family = family_for(8);
        let wishes = Wishes {
            chats: Some(3),
            longest: Some(Pos(524_288)),
            pass: Some(Rows(32_736)),
            ..Wishes::default()
        };
        let mut fit = family.fit(33_775_157_248, &wishes)?;
        let keepers = fit.parts.last().unwrap().keepers.clone();
        let exchange: Mail = Vec::from_iter((0..keepers.len() * 22_020_096).map(|_| AtomicU32::new(0))).leak();
        keepers
            .iter()
            .zip(exchange.chunks(22_020_096))
            .for_each(|(keeper, words)| keeper.bind(words).unwrap());
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let mut parts = std::mem::take(&mut fit.parts);
        let mut sim: Vec<SimCard> = parts
            .iter()
            .enumerate()
            .map(|(r, p)| SimCard::new(p, &keepers[r / 4]))
            .collect();

        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95);
        let mut now = Time(0);
        let mut turn = 0u32;
        let mut salt = 1u32;
        let mut active: BTreeMap<desk::ChatNo, bool> = BTreeMap::new(); // chat -> is_long
        let mut in_flight: VecDeque<Order> = VecDeque::new();
        let mut all_orders: Vec<Order> = vec![];
        let mut queues: Vec<CardQueues> = (0..8).map(|_| CardQueues::default()).collect();
        let mut begun = [0usize; 8];
        let mut gpu_started = [0usize; 8];
        let mut gpu_done = [0usize; 8];
        let mut ended = [0usize; 8];
        let mut log_written = [false; 2];

        let mut orders_total = 0usize;
        let mut loan_orders = 0usize;
        let mut p_only_orders = 0usize;
        let mut cancels_on_x = 0usize;
        let mut cancels_on_both = 0usize;
        let mut cancels_on_p_only = 0usize;

        let make_ask = |n: u32, salt: &mut u32, most: u32| -> Ask {
            *salt = salt.wrapping_add(1);
            let s = *salt;
            let words: Arc<[Word]> = (0..n)
                .map(|i| Word(1000 + (i.wrapping_mul(7919).wrapping_add(s.wrapping_mul(104_729))) % 100_000))
                .collect();
            Ask {
                question: Question { prompt: words, most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
                alone: false,
                every_row: false,
            }
        };

        let poll_runner = |r: usize,
                           queues: &mut [CardQueues],
                           parts: &mut [Share],
                           gpu_done: &[usize],
                           ended: &mut [usize],
                           orders_total: usize,
                           rng: Option<&mut Rng>|
         -> Result<(), String> {
            poll_runner_queues(seed, 8, r, queues, parts, gpu_done, ended, orders_total, rng)
        };

        let mut phase = 0u8; // 0 = warm writer, 1 = optional short + paired long read
        let mut cancel_in: Option<usize> = None;

        while orders_total < target_orders {
            if desk.is_idle() && in_flight.is_empty() {
                if phase == 0 {
                    // Warm carrier and Rule::worth with a short writer so hurried carrier moves populate lent places.
                    let chat = desk.arrive(make_ask(rng.range(16, 96), &mut salt, rng.range(10, 24)), now).unwrap();
                    active.insert(chat, false);
                    phase = 1;
                } else {
                    // Optionally put a short prompt in flight and cancel it immediately before the paired read opens.
                    if rng.below(2) == 0 {
                        let short = desk.arrive(make_ask(rng.range(8, 64), &mut salt, 1), now).unwrap();
                        if let Some(Command::Pass(short_order)) = desk.next_pipeline(now) {
                            all_orders.push(short_order.clone());
                            in_flight.push_back(short_order);
                            let _ = desk.leave(short);
                        } else {
                            active.insert(short, false);
                        }
                    }
                    let len = rng.range(65_537, 170_000);
                    if let Ok(long) = desk.arrive(make_ask(len, &mut salt, rng.range(1, 8)), now) {
                        active.insert(long, true);
                        // Pick cancellation delay covering X-only, X+P, and P-only windows (or let 1/6 finish).
                        cancel_in = match rng.below(6) {
                            0 => Some(rng.range(0, 100) as usize),     // cancel while Group 1 is on X
                            1 => Some(rng.range(101, 205) as usize),   // cancel while Group 1 is on P / Group 2 on X
                            2 => Some(rng.range(1, 30) as usize),      // early cancel on X -> drains alone on P
                            3 => Some(rng.range(206, 360) as usize),   // late cancel on second/third group
                            4 => Some(rng.range(95, 130) as usize),    // right across X->P handoff
                            _ => None,
                        };
                    }
                    phase = u8::from(rng.below(3) != 0);
                }
            }

            while in_flight.len() < AHEAD {
                let Some(Command::Pass(order)) = desk.next_pipeline(now) else { break };
                if crate::read::sweep::Loan::of(&order, 1).is_some() {
                    loan_orders += 1;
                }
                if let Order::Part { work, .. } = &order
                    && work.len() == 2
                    && work[0].is_none()
                    && work[1].as_ref().is_some_and(|w| w.of > 20 && crate::read::sweep::Group::is(&w.chunk))
                {
                    p_only_orders += 1;
                    // While a paired group drains alone on P, sometimes arrive a waiter or cancel any second chat.
                    if active.len() < 3
                        && rng.below(35) == 0
                        && let Ok(c) = desk.arrive(make_ask(rng.range(16, 128), &mut salt, rng.range(1, 4)), now)
                    {
                        active.insert(c, false);
                    }
                }
                all_orders.push(order.clone());
                in_flight.push_back(order);
            }

            if in_flight.is_empty() {
                continue;
            }

            // Trigger scheduled cancellation while `in_flight` reflects live board state.
            if let Some(left) = cancel_in {
                if left == 0 {
                    cancel_in = None;
                    if let Some((&long_chat, _)) = active.iter().find(|&(_, &is_long)| is_long) {
                        if let Some(Order::Part { work, .. }) = in_flight.back()
                            && work.len() == 2
                        {
                            match (work[0].is_some(), work[1].is_some()) {
                                (true, false) => cancels_on_x += 1,
                                (true, true) => cancels_on_both += 1,
                                (false, true) => cancels_on_p_only += 1,
                                (false, false) => (),
                            }
                        }
                        if desk.leave(long_chat) {
                            active.remove(&long_chat);
                        }
                    }
                } else {
                    cancel_in = Some(left - 1);
                }
            }

            let oldest_idx = all_orders.len() - in_flight.len();
            while ended.iter().any(|&e| e <= oldest_idx) {
                let r = rng.below(8);
                let board = r / 4;
                let rank = r % 4;
                let keeper = &keepers[board];
                let words = keeper.words().unwrap();
                match rng.below(23) {
                    0..3 if begun[r] < all_orders.len() => {
                        let o = &all_orders[begun[r]];
                        if !o.passes_by(r, 8) {
                            sim[r].letter(&mut parts[r], o);
                        }
                        queues[r].push(begun[r], o, 8, r);
                        begun[r] += 1;
                    }
                    3..6 if !sim[r].running && gpu_started[r] < begun[r] => {
                        let o = &all_orders[gpu_started[r]];
                        if !o.passes_by(r, 8) {
                            sim[r].start_order(keeper, o)?;
                            if rank == 0 {
                                log_written[board] = false;
                            }
                            gpu_started[r] += 1;
                        } else {
                            gpu_started[r] += 1;
                            gpu_done[r] += 1;
                        }
                    }
                    6..8 if sim[r].running && rank == 0 && !log_written[board] => {
                        let o = &all_orders[gpu_done[r]];
                        if let Order::Write { rounds, .. } = o {
                            let rows = rounds[0].words.len();
                            let log = &words[room::log(&keeper.layers, o.piece())];
                            for (n, word) in log.iter().enumerate() {
                                let layer = n / 36;
                                let route = n % 36;
                                let expert = if route < 6 * rows {
                                    u32::from(routes(o.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                                } else {
                                    EXPERTS as u32
                                };
                                word.store(expert | ((o.piece().0 as u32) << 9), Relaxed);
                            }
                            log_written[board] = true;
                            parts[r].thinks().unwrap();
                        }
                    }
                    8..11 if sim[r].running => {
                        let idx = gpu_done[r];
                        let o = &all_orders[idx];
                        sim[r].finish_order(&parts[r], keeper)?;
                        if rank == 0 {
                            match o {
                                Order::Write { rounds, .. } if !log_written[board] => {
                                    let rows = rounds[0].words.len();
                                    let log = &words[room::log(&keeper.layers, o.piece())];
                                    for (n, word) in log.iter().enumerate() {
                                        let layer = n / 36;
                                        let route = n % 36;
                                        let expert = if route < 6 * rows {
                                            u32::from(routes(o.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                                        } else {
                                            EXPERTS as u32
                                        };
                                        word.store(expert | ((o.piece().0 as u32) << 9), Relaxed);
                                    }
                                    log_written[board] = true;
                                }
                                _ if prompt(o, board).is_some() && !crate::read::sweep::Turn::of(&parts[r].m, o).is_idle_split() => {
                                    let [dir, hist] = room::left(&keeper.layers, o.piece()).map(|area| &words[area]);
                                    dir.iter().zip(&sim[r].directory).for_each(|(w, &p)| w.store(p as u32, Relaxed));
                                    hist.iter().zip(&sim[r].history).for_each(|(w, &h)| w.store(h, Relaxed));
                                }
                                _ => (),
                            }
                        }
                        queues[r].complete_gpu(idx, Some(&mut rng));
                        gpu_done[r] += 1;
                    }
                    11..13 => queues[r].advance_back_gpu(&mut rng),
                    13..17 => {
                        poll_runner(r, &mut queues, &mut parts, &gpu_done, &mut ended, orders_total, Some(&mut rng))?;
                        if rng.below(2) == 0 {
                            parts[r].thinks().unwrap();
                        }
                    }
                    17..19 => {
                        sim[r].carries(&mut parts[r], keeper, false)?;
                    }
                    19 => {
                        // Aggressive carrier bursts so any mistakenly opened lent place is filled immediately.
                        let burst = if rng.below(2) == 0 { 1200 } else { 1 + rng.below(120) };
                        for _ in 0..burst {
                            sim[r].arrive()?;
                            sim[r].carries(&mut parts[r], keeper, false)?;
                            if sim[r].copies.is_empty() {
                                break;
                            }
                        }
                    }
                    20..22 => {
                        sim[r].step_refill()?;
                    }
                    _ => {
                        let (busy, dt) = [(false, -900_000_000i32), (true, 900_000_000), (true, 0)][rng.below(3)];
                        words[room::LINK].store(Link::said(busy, clock().wrapping_add_signed(dt)), Release);
                    }
                }
            }

            let done_order = in_flight.pop_front().unwrap();
            orders_total += 1;
            now = Time(now.0 + if matches!(done_order, Order::Write { .. }) { 30_000 } else { 90_000 });

            for got in desk.done(done_order.piece(), answer(&done_order, &mut turn)) {
                if got.finish.is_some() {
                    active.remove(&got.chat);
                }
            }
        }

        // Drain all remaining chats cleanly.
        for chat in active.keys().copied().collect::<Vec<_>>() {
            let _ = desk.leave(chat);
        }
        while !desk.is_idle() || !in_flight.is_empty() {
            while in_flight.len() < AHEAD {
                let Some(Command::Pass(order)) = desk.next_pipeline(now) else { break };
                if crate::read::sweep::Loan::of(&order, 1).is_some() {
                    loan_orders += 1;
                }
                all_orders.push(order.clone());
                in_flight.push_back(order);
            }
            if in_flight.is_empty() {
                break;
            }
            let oldest_idx = all_orders.len() - in_flight.len();
            while ended.iter().any(|&e| e <= oldest_idx) {
                for r in 0..8 {
                    let board = r / 4;
                    let rank = r % 4;
                    let keeper = &keepers[board];
                    let words = keeper.words().unwrap();
                    if begun[r] < all_orders.len() {
                        let o = &all_orders[begun[r]];
                        if !o.passes_by(r, 8) {
                            sim[r].letter(&mut parts[r], o);
                        }
                        queues[r].push(begun[r], o, 8, r);
                        begun[r] += 1;
                    }
                    if !sim[r].running && gpu_started[r] < begun[r] {
                        let o = &all_orders[gpu_started[r]];
                        if !o.passes_by(r, 8) {
                            sim[r].start_order(keeper, o)?;
                            gpu_started[r] += 1;
                        } else {
                            gpu_started[r] += 1;
                            gpu_done[r] += 1;
                        }
                    }
                    if sim[r].running {
                        let idx = gpu_done[r];
                        let o = &all_orders[idx];
                        sim[r].finish_order(&parts[r], keeper)?;
                        if rank == 0 {
                            match o {
                                Order::Write { rounds, .. } => {
                                    let rows = rounds[0].words.len();
                                    let log = &words[room::log(&keeper.layers, o.piece())];
                                    for (n, word) in log.iter().enumerate() {
                                        let layer = n / 36;
                                        let route = n % 36;
                                        let expert = if route < 6 * rows {
                                            u32::from(routes(o.piece().0, keeper.layers.start + layer, route / 6)[route % 6])
                                        } else {
                                            EXPERTS as u32
                                        };
                                        word.store(expert | ((o.piece().0 as u32) << 9), Relaxed);
                                    }
                                }
                                _ if prompt(o, board).is_some() && !crate::read::sweep::Turn::of(&parts[r].m, o).is_idle_split() => {
                                    let [dir, hist] = room::left(&keeper.layers, o.piece()).map(|area| &words[area]);
                                    dir.iter().zip(&sim[r].directory).for_each(|(w, &p)| w.store(p as u32, Relaxed));
                                    hist.iter().zip(&sim[r].history).for_each(|(w, &h)| w.store(h, Relaxed));
                                }
                                _ => (),
                            }
                        }
                        queues[r].complete_gpu(idx, None);
                        gpu_done[r] += 1;
                    }
                    sim[r].step_refill()?;
                    poll_runner(r, &mut queues, &mut parts, &gpu_done, &mut ended, orders_total, None)?;
                    parts[r].thinks().unwrap();
                    sim[r].carries(&mut parts[r], keeper, false)?;
                    sim[r].arrive()?;
                }
            }
            let done_order = in_flight.pop_front().unwrap();
            orders_total += 1;
            now = Time(now.0 + 90_000);
            let _ = desk.done(done_order.piece(), answer(&done_order, &mut turn));
        }

        for (r, card) in sim.iter_mut().enumerate() {
            while !card.refill_queue.is_empty() {
                card.step_refill()?;
            }
            if card.refill_state != RefillState::Free || card.loaned_places.iter().any(|&x| x) {
                return Err(format!("paired-cancel hunt seed {seed}: rank {r} leaked refill/loan state {:?}", card.refill_state));
            }
            if card.loans_opened != card.loans_closed {
                return Err(format!("paired-cancel hunt seed {seed}: rank {r} loans {}/{}", card.loans_opened, card.loans_closed));
            }
            while !card.copies.is_empty() {
                card.arrive()?;
            }
        }
        assert!(p_only_orders > 0, "hunt must exercise groups draining alone on P");
        assert!(sim[4].loans_opened > 0 && sim[4].loans_opened == sim[4].loans_closed);
        eprintln!(
            "PAIRED CANCEL HUNT OK seed={seed} orders={orders_total} loan_orders={loan_orders} loans={}/{} p_only_orders={p_only_orders} cancels=(x:{cancels_on_x}, both:{cancels_on_both}, p_only:{cancels_on_p_only})",
            sim[4].loans_opened, sim[4].loans_closed
        );
        Ok(())
    }
}

/// Proves the model catches a `Carrier` vs `Beside` race on `bank.pool` without event ordering,
/// passes with `runner::bank::BankOrder`, and keeps `opens && ours` valid when another chat's
/// group (large or small) opens behind an orphaned layer-0 head start.
#[test]
fn carrier_waits_for_beside_before_writing_bank_pool() {
    std::thread::scope(|all| {
        all.spawn(|| {
            // Solo 128K prompt on four cards: all three group boundaries must reuse layer 0's head start.
            let (starts, reused) = bank_model::run_solo_128k_head_starts()
                .unwrap_or_else(|why| panic!("solo 128K on 4 cards failed: {why}"));
            assert_eq!((starts, reused), (3, 3), "4-card solo 128K head starts not reused");
        });
        for cards in [4, 8] {
            all.spawn(move || {
                // Without `BankOrder`, carrier starts writing into bank.pool while layer 0's head start is in flight.
                let err = bank_model::run_departure_and_carrier(cards, false)
                    .expect_err("expected carrier vs beside race without BankOrder");
                assert!(
                    err.contains("races with un-waited Beside BankBring") && err.contains("layer 0"),
                    "{cards} cards: unexpected error: {err}"
                );
            });
            all.spawn(move || {
                // With `BankOrder`, carrier waits on both halves' `come` events before writing into bank.pool.
                let (head_starts, waits, to_bank) = bank_model::run_departure_and_carrier(cards, true)
                    .unwrap_or_else(|why| panic!("{cards} cards with BankOrder failed: {why}"));
                assert!(head_starts >= 1 && waits >= 2 && to_bank > 0, "{cards} cards: ({head_starts}, {waits}, {to_bank})");
            });
            for next_words in [20_000u32, 10_000] {
                all.spawn(move || {
                    // Another chat's group (large and small) opening with `opens && ours == true` behind an orphaned head start.
                    let (starts, reused) = bank_model::run_other_chat_opens_and_ours(cards, next_words)
                        .unwrap_or_else(|why| panic!("{cards} cards, {next_words} words opens && ours failed: {why}"));
                    assert!(starts >= 1 && reused >= 1, "{cards} cards, {next_words} words: starts={starts}, reused={reused}");
                });
            }
        }
    });
}

#[test]
#[ignore = "randomized hunt; run in 8 processes with HUNT_SEED/HUNT_CARDS/HUNT_CHATS/HUNT_ORDERS"]
fn hunt_random_chats() {
    let seed = std::env::var("HUNT_SEED").map_or(1u64, |v| v.parse().unwrap());
    let cards = std::env::var("HUNT_CARDS").map_or(4usize, |v| v.parse().unwrap());
    let chats = std::env::var("HUNT_CHATS").map_or(3u8, |v| v.parse().unwrap());
    let orders = std::env::var("HUNT_ORDERS").map_or(3_000usize, |v| v.parse().unwrap());
    let pictures = std::env::var("HUNT_PICTURES").is_ok_and(|v| v == "1");
    if let Err(why) = bank_model::hunt(seed, cards, chats, orders, pictures) {
        panic!("{why}");
    }
}

#[test]
#[ignore = "randomized paired-cancellation hunt; 10,000 orders"]
fn hunt_paired_cancellations() {
    let seed = std::env::var("HUNT_SEED").map_or(1u64, |v| v.parse().unwrap());
    let orders = std::env::var("HUNT_ORDERS").map_or(10_000usize, |v| v.parse().unwrap());
    if let Err(why) = bank_model::hunt_paired_cancellations(seed, orders) {
        panic!("{why}");
    }
}

/// On four and eight cards at 32 GB, one chat writes across a `Beyond` key border while another
/// chat's 32,720-word prompt is read in groups. The writer's round must not clear live bank tags.
#[test]
fn writer_crossing_key_border_leaves_readers_bank_tags_intact() {
    std::thread::scope(|all| {
        for cards in [4, 8] {
            all.spawn(move || {
                if let Err(why) = bank_model::run_two_long_chats(cards) {
                    panic!("{cards} cards: {why}");
                }
            });
        }
    });
}

#[test]
fn eight_card_plan_with_full_384_expert_layer_fits_and_logs_rounds() {
    use crate::sweep_tests::family_for;
    use doors::Launch;
    use model::{Family, Wishes};
    use units::{Pos, Rows};

    // Eight cards with 40 GiB each give Board 0 enough memory for at least one layer to hold all
    // 384 experts resident. Cache::write omits ExpertsKeepSix, so round.rs leaves ExpertsPlacedSix
    // (whose carried buffer overlaps loans() in m.temp and which never writes room::log for Keeper).
    let wishes = Wishes { chats: Some(1), longest: Some(Pos(65_536)), pass: Some(Rows(32_736)), ..Wishes::default() };
    let fit = family_for(8)
        .fit(40 << 30, &wishes)
        .unwrap_or_else(|why| panic!("8 cards at 40 GiB failed to fit: {why}"));
    for (board, part) in fit.parts.iter().step_by(4).enumerate() {
        let shape = part.recorded()[0].clone();
        let steps = part.steps(&shape);
        for (&layer, cache) in &part.m.caches {
            if !part.m.stage.layers().contains(&layer) {
                continue;
            }
            if cache.residents() == 384 {
                let has_host = steps.iter().any(|s| matches!(s, Step::Run(Launch::ExpertsHostSix(d)) if d.layer as usize == layer));
                assert!(has_host, "board {board} layer {layer} (384 residents) emitted no ExpertsHostSix log write");
            }
        }
    }
}

#[path = "loan_tests.rs"]
mod loan_tests;
