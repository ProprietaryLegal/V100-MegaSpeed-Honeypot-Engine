// SPDX-License-Identifier: Apache-2.0
//! CPU estimates. Inputs and arithmetic are in RULES.md. This drives the public Desk.
use desk::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_cold_read_then_one_round() {
        // 16 rows at 31,000 + 198 per row. The one remaining word needs the smallest write.
        let out = simulate(Policy::Bounded, &[Job::new(0, 16, 2, false)]);
        assert_eq!((out.words, out.first, out.gap, out.elapsed), (2, 34_168, 9_970, 44_138));
    }

    #[test]
    fn the_bench_sums_each_stream_after_its_own_first_word() {
        // Two non-overlapping streams, each with one word after the first.
        // 2 * 1,000,000 / 9,970 = 200.60 words/s even though they waited.
        let out = simulate(Policy::Fifo, &[Job::new(0, 16, 2, false); 2]);
        assert_eq!((100.0 * out.streams_per_s).round(), 20_060.0);
    }

    #[test]
    fn four_warm_mixes_beat_serial_service() {
        for n in [2, 4, 8, 16] {
            let jobs = together(n);
            let base = simulate(Policy::Fifo, &jobs);
            let out = simulate(Policy::Bounded, &jobs);
            assert_eq!(out.words, 500 * n);
            assert!(out.elapsed < base.elapsed && out.first < base.first);
            assert!(out.gap <= 250_000);
        }
    }

    #[test]
    fn a_tighter_budget_shortens_a_real_interruption() {
        let old = simulate(Policy::Separate, &arrival());
        let new = simulate(Policy::Bounded, &arrival());
        assert!(old.gap > 250_000 && new.gap <= 250_000);
        assert_eq!(old.words, new.words);
        assert!(new.first > 0 && new.words == 2_000);
    }

    #[test]
    fn muse_full_reservations_on_the_small_pool_run_one_at_a_time() {
        // A 4,000-row prompt is priced at the 4,096-row pass, followed
        // by 399 solo writes priced at the 8-row pass.
        let s = pressure(Muse::Grouped, 4000, Rows(u32::MAX));
        let read = 30_000 + 4096 * 770;
        let write = 26_000 + 8 * 500;
        let one = read + 399 * write;
        assert_eq!((s.elapsed, s.first, s.gap), (16 * one, 15 * one + read, write));
    }

    #[test]
    fn unbounded_questions_compete_for_the_actual_page_balance() {
        // Full holds are 16,384 / 4,000 pages on the two pools. The
        // smaller holds are 314 and 254 pages for a 4,000-row prompt.
        for (pages, ahead, initial, returns) in [
            (68_037, Rows(u32::MAX), 4, false),
            (68_037, Settings::DEFAULT_AHEAD, 16, false),
            (4_000, Rows(u32::MAX), 1, false),
            (4_000, Settings::DEFAULT_AHEAD, 12, false),
            (4_000, Rows(64), 15, true),
        ] {
            for family in [Muse::Eight, Muse::Grouped] {
                let s = pressure(family, pages, ahead);
                assert_eq!(s.words, 16 * 400);
                if matches!(family, Muse::Eight) {
                    assert_eq!(s.initial, initial);
                } else if returns {
                    assert!(s.writers_back > 0);
                } else {
                    assert!(s.gap <= 600_000);
                }
                assert_eq!(s.before_finish, initial);
                assert_eq!(s.put_back > 0, returns);
            }
        }
    }
}

// Four-card timings. A mixed pass assumes no extra fixed cost.
const WRITE: [Pass; 6] =
    [Pass::new(2, 9970), Pass::new(3, 10190), Pass::new(5, 10570), Pass::new(8, 11350), Pass::new(16, 14690), Pass::new(32, 19630)];
const READ_ROWS: [u32; 12] = [1, 2, 4, 8, 16, 64, 256, 512, 768, 1024, 2048, 4096];
// Words returned per solo round (thousandths), in the bench's rotation.
const KEPT: [u32; 4] = [2248, 2606, 3018, 4336];

#[derive(Clone, Copy, Debug)]
enum Policy {
    Fifo,
    Separate,
    Bounded,
    Mixed,
}

impl Policy {
    fn plan(self) -> Batching {
        Batching {
            company: vec![],
            common: 8192,
            window: Window::Paged { pages: 6200, rows: Rows(2048) },
            mixed: matches!(self, Self::Mixed),
            read: READ_ROWS.map(|n| Pass::new(n, 31000 + 198 * u64::from(n))).to_vec(),
            write: WRITE.to_vec(),
            drafts: (1..=16).map(|n| Rows((32 / n - 1).min(7))).collect(),
            max_wait: Time(if matches!(self, Self::Separate | Self::Fifo) { 500_000 } else { 250_000 }),
        }
    }
}

#[derive(Clone, Copy)]
struct Job {
    arrival: u64,
    prompt: u32,
    words: u32,
    warm: bool,
}

impl Job {
    fn new(arrival: u64, prompt: u32, words: u32, warm: bool) -> Self {
        Self { arrival, prompt, words, warm }
    }
    fn request(self, i: usize, most: u32) -> Ask {
        // Distinct texts by construction, except for the identical warm-up.
        let prompt = (0..self.prompt).map(|n| Word(1 + i as u32 + n * 16)).collect();
        let question = Question { more: None, prompt, most: Rows(most), ends: [Word(0)].into(), draw: Draw::new(1.0, 1.0, 0, 0.0, i as u64 + 1).unwrap() };
        Ask { question, alone: false, every_row: false }
    }
}

fn together(n: u32) -> Vec<Job> {
    vec![Job::new(0, 4000, 500, true); n as usize]
}

fn arrival() -> [Job; 4] {
    [
        Job::new(0, 4000, 500, true),
        Job::new(100_000, 29952, 500, false),
        Job::new(200_000, 1157, 500, false),
        Job::new(300_000, 8136, 500, false),
    ]
}

#[derive(Default)]
struct Stats {
    words: u32,
    streams_per_s: f64,
    elapsed: u64,
    first: u64,
    first_sum: u64,
    gap: u64,
    mixed_passes: u32,
    initial: usize,
    before_finish: usize,
    put_back: usize,
    writers_back: usize,
}

fn cost(table: &[Pass], rows: u32) -> u64 {
    table.iter().find(|p| p.rows.0 >= rows).expect("no recorded pass of this size").cost.0
}

fn simulate(policy: Policy, jobs: &[Job]) -> Stats {
    let plan = policy.plan();
    let slots = if matches!(policy, Policy::Fifo) { 1 } else { 16 };
    let settings = Settings { slots, longest: Pos(131072), company_us: 0 };
    run(plan, settings.into(), jobs, Limit::Requested)
}

#[derive(Clone, Copy)]
enum Limit {
    Requested,
    Open,
}

#[derive(Clone, Copy, Debug)]
enum Muse {
    Eight,
    Grouped,
}

fn pressure(family: Muse, common: u32, ahead: Rows) -> Stats {
    // Eight handles up to 8 rows. Grouped reads up to 4096 rows and writes up to 64.
    // Both comparisons use sixteen windows, sixteen slots and no drafts.
    let mut plan = Batching {
        company: vec![],
        common,
        window: Window::Paged { pages: 16 * 130, rows: Rows(2048) },
        mixed: false,
        read: vec![Pass::new(8, 30_000)],
        write: vec![Pass::new(8, 30_000)],
        max_wait: Time(200_000),
        drafts: vec![Rows(0); 16],
    };
    if matches!(family, Muse::Grouped) {
        plan.window = Window::Paged { pages: 16 * 130 + 4096 / PAGE, rows: Rows(2048) };
        plan.read = [8, 64, 256, 512, 1024, 2048, 4096].map(|n| Pass::new(n, 30_000 + 770 * u64::from(n))).to_vec();
        plan.write = [8, 16, 32, 64].map(|n| Pass::new(n, 26_000 + 500 * u64::from(n))).to_vec();
        plan.max_wait = Time(600_000);
    }
    let settings = Settings { slots: 16, longest: Pos((common * 16).min(262_144)), company_us: 0 };
    run(plan, settings.with_ahead(ahead), &[Job::new(0, 4000, 400, false); 16], Limit::Open)
}

fn run(plan: Batching, settings: BatchSettings, jobs: &[Job], limit: Limit) -> Stats {
    let mut desk = Desk::new(plan.clone(), settings);
    let drafts = plan.drafts.iter().max().unwrap().0 as usize;
    let mut base = 0;
    for (i, job) in jobs.iter().enumerate().filter(|(_, j)| j.warm) {
        base = desk.arrive(job.request(i, 1), Time(0)).unwrap().0;
        while !desk.is_idle() {
            let order = desk.next(Time(0)).unwrap();
            let replies = order.answers().iter().map(|_| Said { logs: None, words: vec![Word(1)], drafts: Drafts::default() }).collect();
            desk.done(order.piece(), replies);
        }
    }
    let index = |c: ChatNo| (c.0 - base - 1) as usize;
    let mut out = Stats::default();
    let mut last = vec![None; jobs.len()];
    let mut first = vec![0; jobs.len()];
    let mut fraction = vec![0; jobs.len()];
    let mut begun = vec![false; jobs.len()];
    let mut any_finished = false;
    let mut delivered = vec![0; jobs.len()];
    let mut waiting = jobs.iter().enumerate().peekable();
    while !desk.is_idle() || waiting.peek().is_some() {
        if desk.is_idle() {
            out.elapsed = out.elapsed.max(waiting.peek().unwrap().1.arrival);
        }
        while waiting.peek().is_some_and(|(_, job)| job.arrival <= out.elapsed) {
            let (i, job) = waiting.next().unwrap();
            let most = match limit {
                Limit::Requested => job.words,
                Limit::Open => settings.settings.longest.0 - job.prompt,
            };
            let no = desk.arrive(job.request(i, most), Time(job.arrival)).unwrap();
            assert_eq!(index(no), i);
        }
        let order = desk.next(Time(out.elapsed)).expect("stalled");
        let mut returns = vec![];
        let mut rows = 0;
        let table = match &order {
            Order::Read { chunks, .. } => {
                out.mixed_passes += u32::from(chunks.iter().any(|c| matches!(c, Chunk::Write(_))));
                for chunk in chunks {
                    rows += chunk.rows().0;
                    match chunk {
                        Chunk::Read(p) => {
                            if p.start.is_some() {
                                if std::mem::replace(&mut begun[index(p.chat)], true) {
                                    out.put_back += 1;
                                    out.writers_back += usize::from(last[index(p.chat)].is_some());
                                } else {
                                    out.initial += usize::from(out.words == 0);
                                    out.before_finish += usize::from(!any_finished);
                                }
                            }
                            if p.last.is_some() {
                                returns.push((p.chat, 1));
                            }
                        }
                        Chunk::Write(r) => returns.push((r.chat, r.rows.0)),
                    }
                }
                &plan.read
            }
            Order::Write { rounds, .. } => {
                for r in rounds {
                    rows += r.rows.0;
                    returns.push((r.chat, r.rows.0));
                }
                &plan.write
            }
            Order::Part { .. } | Order::Guess { .. } | Order::See { .. } => panic!("not a single-stage pass"),
        };
        out.elapsed += cost(table, rows);
        let said = returns
            .into_iter()
            .map(|(chat, rows)| {
                let i = index(chat);
                let mut kept = 1;
                if last[i].is_some() {
                    fraction[i] += KEPT[i % 4];
                    kept = (fraction[i] / 1000).min(rows);
                    fraction[i] %= 1000;
                }
                let mut words = vec![Word(9); kept as usize];
                let remaining = jobs[i].words - delivered[i];
                if matches!(limit, Limit::Open) && remaining <= kept {
                    words[remaining as usize - 1] = Word(0);
                }
                Said { logs: None, words, drafts: Drafts { chances: vec![], words: vec![Word(9); drafts], parents: vec![] } }
            })
            .collect();
        for got in desk.done(order.piece(), said) {
            let i = index(got.chat);
            out.words += got.words.len() as u32;
            delivered[i] += got.words.len() as u32;
            if got.finish.is_some() {
                any_finished = true;
                assert_eq!(delivered[i], jobs[i].words);
                if matches!(limit, Limit::Open) {
                    assert_eq!(got.finish, Some(Finish::EndWord(Word(0))));
                }
            }
            match last[i].replace(out.elapsed) {
                None => {
                    first[i] = out.elapsed;
                    let wait = out.elapsed - jobs[i].arrival;
                    out.first = out.first.max(wait);
                    out.first_sum += wait;
                }
                Some(at) => out.gap = out.gap.max(out.elapsed - at),
            }
            if got.finish.is_some() && jobs[i].words > 1 {
                out.streams_per_s += 1e6 * f64::from(jobs[i].words - 1) / (out.elapsed - first[i]) as f64;
            }
        }
    }
    assert_eq!(out.words, jobs.iter().map(|j| j.words).sum());
    out
}

// Use the desk's actual orders to count rows. Rotate which chat gets
// each kind of follow-up so the result does not depend on arrival order.
fn window_reads(window_pages: u32) -> [u32; 4] {
    let mut read = [0; 4];
    for turn in 0..4 {
        let mut plan = Policy::Bounded.plan();
        plan.window = Window::Paged { pages: window_pages, rows: Rows(2048) };
        let mut desk = Desk::new(plan, Settings { slots: 1, longest: Pos(8192), company_us: 0 });
        let mut run = |question| {
            desk.arrive(question, Time(0)).unwrap();
            let mut rows = 0;
            while !desk.is_idle() {
                let Order::Read { piece, chunks } = desk.next(Time(0)).unwrap() else { panic!() };
                let [Chunk::Read(p)] = chunks.as_slice() else { panic!() };
                rows += p.rows.0;
                let said = p.last.map(|_| Said { logs: None, words: vec![Word(9)], drafts: Drafts::default() });
                desk.done(piece, said.into_iter().collect());
            }
            rows
        };
        for i in 0..4 {
            assert_eq!(run(Job::new(0, 4096, 1, false).request(i, 1)), 4096);
        }
        for i in 0..4 {
            let kind = (i + turn) % 4;
            let mut a = Job::new(0, if kind == 1 { 5072 } else { 4096 }, 1, false).request(i, 1);
            if kind >= 2 {
                std::sync::Arc::make_mut(&mut a.question.prompt)[if kind == 2 { 3072 } else { 2048 }] = Word(100_000);
            }
            read[kind] += run(a);
        }
    }
    read
}

// -- 12-card (three boards: X, Y, P) multi-chat writing simulator -------------------------

/// Per-board times [X, Y, P], host launch `put_x`, and per-hop transfer in microseconds.
/// MEASURED 1 January 2027 (`answers/many2-trace.txt` 04:07Z–04:12Z `8eea189b` & `answers/rounds.txt` `86ffa620`):
///   1 chat (recorded, put_x = 100 us):
///     2r X 3.02 way 8.8, 3r X 3.30 way 9.5, 4r X 3.60 way 10.3, 5r X 3.95 way 11.1, 6r X 4.28 way 12.0
///   2 chats (unrecorded, put_x = 1100 us):
///     5r X 5.20 way 15.1, 6r X 5.50 way 15.9, 7r X 5.83 way 16.7, 8r X 6.00 way 17.8
///   3 chats (unrecorded, put_x = 1100 us):
///     8r X 6.19 / Y 5.30 / P 6.55 (way 19.56 ms)
fn staged_cost(chats: usize, rows: usize) -> ([u64; 3], u64, u64) {
    assert!((1..=4).contains(&chats) && (1..=8).contains(&rows));
    match chats {
        1 => {
            let boards = [
                [2740, 2320, 2740], // 1r (way 8.10 ms)
                [3020, 2460, 3020], // 2r (way 8.80 ms)
                [3300, 2600, 3300], // 3r (way 9.50 ms)
                [3600, 2800, 3600], // 4r (way 10.30 ms)
                [3950, 2900, 3950], // 5r (way 11.10 ms)
                [4280, 3140, 4280], // 6r (way 12.00 ms)
                [4600, 3400, 4600],
                [4920, 3660, 4920],
            ];
            (boards[rows - 1], 100, 100)
        }
        2 => {
            let beat = [0u64, 4300, 4600, 4900, 5200, 5500, 5830, 6000][rows - 1];
            let way = [0u64, 12400, 13300, 14200, 15100, 15900, 16700, 17800][rows - 1];
            let put = 1100;
            let hop = 100;
            let y = way.saturating_sub(put + 2 * hop + 2 * beat);
            ([beat, y, beat], put, hop)
        }
        3 => {
            let r = rows as u64;
            let x = 6190 - (8 - r) * 290;
            let y = 5520 - (8 - r) * 270;
            let p = 6550 - (8 - r) * 290;
            ([x, y, p], 1100, 100)
        }
        4 => {
            let r = rows as u64;
            let x = 6900 - (8 - r) * 290;
            let y = 6110 - (8 - r) * 270;
            let p = 7800 - (8 - r) * 290;
            ([x, y, p], 1100, 100)
        }
        _ => unreachable!(),
    }
}

/// Card-side `worth` (kernels/draft/spark_chain.cu:115) with `row_cost = 0.05` on three boards.
fn card_worth(p: f64) -> usize {
    let cost = 0.05;
    let mut chain = 1.0;
    let mut tokens = 1.0;
    let mut best = 1.0 / (1.0 - 5.0 * cost);
    let mut n = 0;
    for i in 0..5 {
        chain *= p;
        tokens += chain;
        let rate = tokens / (1.0 - (4 - i) as f64 * cost);
        if rate > best {
            best = rate;
            n = i + 1;
        }
    }
    n
}

fn expected_words(p: f64, rows: usize) -> f64 {
    let mut chain = 1.0;
    let mut sum = 1.0;
    for _ in 1..rows {
        chain *= p;
        sum += chain;
    }
    sum
}

#[derive(Clone, Copy, Debug)]
enum StagedRule {
    Old,
    Balanced3,
    DeskStep1,
    DeskTimed,
    DeskTimedCheap,
}

impl StagedRule {
    fn name(self) -> &'static str {
        match self {
            Self::Old => "old",
            Self::Balanced3 => "bal-3",
            Self::DeskStep1 => "step1",
            Self::DeskTimed => "timed",
            Self::DeskTimedCheap => "timed-cheap",
        }
    }

    fn pick(self, ready: &[(usize, usize)], in_line: usize, writers: usize) -> Option<Vec<(usize, usize)>> {
        const B: usize = 3;
        const MAX_ROWS: usize = 8;
        if in_line >= B || ready.is_empty() {
            return None;
        }
        if writers <= B || ready.len() < 2 {
            return Some(vec![ready[0]]);
        }
        match self {
            Self::Old => {
                let (c0, w0) = ready[0];
                let (c1, w1) = ready[1];
                if w0 + w1 <= MAX_ROWS {
                    let mut chosen = vec![(c0, w0), (c1, w1)];
                    let mut total = w0 + w1;
                    for &(c, w) in ready.iter().skip(2) {
                        if chosen.len() == 4 {
                            break;
                        }
                        if total + w <= MAX_ROWS {
                            chosen.push((c, w));
                            total += w;
                        }
                    }
                    Some(chosen)
                } else {
                    let half = MAX_ROWS / 2;
                    let r0 = w0.min(MAX_ROWS - w1.min(half));
                    let r1 = MAX_ROWS - r0;
                    Some(vec![(c0, r0), (c1, r1)])
                }
            }
            Self::Balanced3 => {
                let slots = B - in_line;
                let k = ready.len().div_ceil(slots).min(4).min(ready.len());
                if k == 1 {
                    return Some(vec![ready[0]]);
                }
                let mut rows = vec![1usize; k];
                let mut left = MAX_ROWS - k;
                while left > 0 {
                    let mut gave = false;
                    for i in 0..k {
                        if left == 0 {
                            break;
                        }
                        if rows[i] < ready[i].1 {
                            rows[i] += 1;
                            left -= 1;
                            gave = true;
                        }
                    }
                    if !gave {
                        break;
                    }
                }
                Some((0..k).map(|i| (ready[i].0, rows[i])).collect())
            }
            Self::DeskStep1 | Self::DeskTimed | Self::DeskTimedCheap => unreachable!("handled by simulate_staged_desk"),
        }
    }
}

#[derive(Clone, Debug)]
struct SimStagedModel {
    inner: DeepSeekV41,
    times: Option<WriteTimes>,
}

impl Model for SimStagedModel {
    type Memory = Memory;
    type Proposal = Drafts;
    fn multi_write_rows(&self) -> usize { 8 }
    fn write_times(&self) -> Option<&WriteTimes> { self.times.as_ref() }
    fn sizes(&self) -> Sizes { self.inner.sizes() }
    fn lag(&self) -> &[u8] { self.inner.lag() }
    fn lends(&self) -> bool { self.inner.lends() }
    fn next_chunk(&self, reading: &Reading) -> Cut { self.inner.next_chunk(reading) }
    fn unused(&self) -> Self::Memory { self.inner.unused() }
    fn begin(&self, m: &mut Self::Memory, s: Start, saved: Option<Self::Memory>) { self.inner.begin(m, s, saved) }
    fn ordered(&self, m: &mut Self::Memory, to: Pos, p: &std::sync::Arc<[Word]>) { self.inner.ordered(m, to, p) }
    fn pick_up(&self, m: &Self::Memory, r: Option<&Record>, w: &[Word]) -> Option<Start> { self.inner.pick_up(m, r, w) }
    fn reach(&self) -> Rows { self.inner.reach() }
}

struct StagedOut {
    words_per_s: f64,
    x_idle_pct: f64,
    mean_turn_ms: f64,
}

/// Cheaper per-chat times (ESTIMATE after `ds12-round` + `old-decode` fuse per-chat launches: -0.5..1.0 ms/board).
const CHEAP_TIMES: WriteTimes = WriteTimes {
    beat: [
        [2740, 3020, 3300, 3600, 3950, 4280,    0,    0],
        [   0, 3450, 3650, 3850, 4050, 4250, 4450, 4650],
        [   0,    0, 3800, 4000, 4200, 4400, 4600, 4800],
        [   0,    0,    0, 4200, 4400, 4600, 4800, 5000],
    ],
    way: [
        [8100,  8800,  9500, 10300, 11100, 12000,     0,     0],
        [   0, 10000, 10600, 11200, 11800, 12400, 13000, 13600],
        [   0,     0, 11000, 11600, 12200, 12800, 13400, 14000],
        [   0,     0,     0, 12200, 12800, 13400, 14000, 14600],
    ],
    part_us: 16_800,
};

fn staged_cost_cheap(chats: usize, rows: usize) -> ([u64; 3], u64, u64) {
    if chats == 1 {
        return staged_cost(1, rows);
    }
    let r = rows as u64;
    let extra = (chats as u64 - 2) * 250;
    let x = 4650 + extra - (8 - r) * 220;
    let y = 4200 + extra - (8 - r) * 200;
    let p = 4850 + extra - (8 - r) * 200;
    ([x, y, p], 250, 100)
}

fn simulate_staged_desk(chats: usize, probs: &[f64], times: Option<WriteTimes>, cheap: bool) -> StagedOut {
    const ROUNDS_TOTAL: usize = 1200;
    const WARMUP: usize = 120;
    let mut desk = Desk::new(
        SimStagedModel { inner: DeepSeekV41::three_stages(), times },
        Settings { slots: chats.max(1) as u8, longest: Pos(65_536), company_us: 0 },
    );
    let mut chat_ids = Vec::with_capacity(chats);
    for k in 0..chats {
        let prompt = (0..32).map(|i| Word(100 + (k as u32) * 100 + i)).collect();
        let q = Question { more: None, prompt, most: Rows(30_000), ends: [].into(), draw: Draw::Greedy };
        chat_ids.push(desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap());
    }
    // Finish all prompts so all writers begin ready together with an empty pipeline.
    let mut line = std::collections::VecDeque::new();
    let mut ready_chats = vec![false; chats];
    let make_drafts = |p: f64| {
        let kept = card_worth(p);
        if times.is_some() {
            let mut all = 1.0f32;
            let chances = (0..5)
                .map(|i| {
                    all *= p as f32;
                    Chance::of_worth(all, i < kept).unwrap()
                })
                .collect();
            Drafts { words: (0..5).map(|j| Word(500 + j as u32)).collect(), parents: vec![], chances }
        } else {
            Drafts { words: (0..kept).map(|j| Word(500 + j as u32)).collect(), parents: vec![], chances: vec![] }
        }
    };
    while ready_chats.iter().any(|&r| !r) {
        while let Some(order) = desk.next(Time(0)) {
            line.push_back(order);
        }
        let done = line.pop_front().expect("stalled during warmup");
        let said = done
            .answers()
            .iter()
            .map(|c| {
                let idx = chat_ids.iter().position(|id| id == c).unwrap();
                ready_chats[idx] = true;
                Said { words: vec![Word(42)], logs: None, drafts: make_drafts(probs[idx % probs.len()]) }
            })
            .collect();
        desk.done(done.piece(), said);
    }
    while let Some(done) = line.pop_front() {
        let said = done
            .answers()
            .iter()
            .map(|c| {
                let idx = chat_ids.iter().position(|id| id == c).unwrap();
                Said { words: vec![Word(42)], logs: None, drafts: make_drafts(probs[idx % probs.len()]) }
            })
            .collect();
        desk.done(done.piece(), said);
    }

    struct InFlight {
        piece: PieceNo,
        chats: Vec<(usize, usize)>,
        done_p: u64,
    }
    let mut step = vec![0usize; chats];
    let mut turn_start = vec![0u64; chats];
    let mut x_free = 0u64;
    let mut y_free = 0u64;
    let mut p_free = 0u64;
    let mut x_cpu_free = 0u64;
    let mut now = 0u64;
    let mut flight: Vec<InFlight> = Vec::new();
    let mut completed = 0usize;
    let mut measure_start = 0u64;
    let mut x_busy_measured = 0u64;
    let mut words_measured = 0.0f64;
    let mut turn_sum_us = 0u64;
    let mut turn_count = 0u64;

    while completed < ROUNDS_TOTAL {
        while flight.len() < 4 {
            let Some(order) = desk.next(Time(now)) else { break };
            let Order::Write { piece, rounds } = order else { panic!("expected Write") };
            let chosen: Vec<(usize, usize)> = rounds
                .iter()
                .map(|r| (chat_ids.iter().position(|&id| id == r.chat).unwrap(), r.rows.0 as usize))
                .collect();
            let total_rows: usize = chosen.iter().map(|&(_, r)| r).sum();
            let ([tx, ty, tp], put_x, hop) = if cheap {
                staged_cost_cheap(chosen.len(), total_rows)
            } else {
                staged_cost(chosen.len(), total_rows)
            };
            let cpu_done = now.max(x_cpu_free) + put_x;
            x_cpu_free = cpu_done;
            let start_x = x_free.max(cpu_done);
            let end_x = start_x + tx;
            let start_y = y_free.max(end_x + hop);
            let end_y = start_y + ty;
            let start_p = p_free.max(end_y + hop);
            let end_p = start_p + tp;
            x_free = end_x;
            y_free = end_y;
            p_free = end_p;
            if completed >= WARMUP {
                x_busy_measured += tx;
            }
            flight.push(InFlight { piece, chats: chosen, done_p: end_p });
        }
        let idx = flight.iter().enumerate().min_by_key(|(_, f)| f.done_p).unwrap().0;
        let done = flight.remove(idx);
        now = done.done_p;
        completed += 1;
        if completed == WARMUP {
            measure_start = now;
        }
        let mut said = Vec::with_capacity(done.chats.len());
        for (c, rows) in done.chats {
            let p = probs[(step[c] + c) % probs.len()];
            let w = expected_words(p, rows);
            if completed > WARMUP {
                words_measured += w;
                turn_sum_us += now - turn_start[c];
                turn_count += 1;
            }
            turn_start[c] = now;
            step[c] += 1;
            let next_p = probs[(step[c] + c) % probs.len()];
            said.push(Said { words: vec![Word(42)], logs: None, drafts: make_drafts(next_p) });
        }
        desk.done(done.piece, said);
    }
    let elapsed = now - measure_start;
    StagedOut {
        words_per_s: words_measured * 1e6 / elapsed as f64,
        x_idle_pct: 100.0 * (elapsed.saturating_sub(x_busy_measured)) as f64 / elapsed as f64,
        mean_turn_ms: turn_sum_us as f64 / turn_count.max(1) as f64 / 1e3,
    }
}

fn simulate_staged(rule: StagedRule, chats: usize, probs: &[f64]) -> StagedOut {
    match rule {
        StagedRule::DeskStep1 => return simulate_staged_desk(chats, probs, None, false),
        StagedRule::DeskTimed => return simulate_staged_desk(chats, probs, Some(DeepSeekV41::THREE_BOARD_TIMES), false),
        StagedRule::DeskTimedCheap => return simulate_staged_desk(chats, probs, Some(CHEAP_TIMES), true),
        _ => {}
    }
    const ROUNDS_TOTAL: usize = 1200;
    const WARMUP: usize = 120;
    let ahead = 3usize;

    struct InFlight {
        chats: Vec<(usize, usize)>, // (chat_idx, rows)
        done_p: u64,
    }

    let mut ready = vec![true; chats];
    let mut last_piece = vec![0u64; chats];
    let mut step = vec![0usize; chats];
    let mut turn_start = vec![0u64; chats];
    let mut piece = 0u64;

    let mut x_free = 0u64;
    let mut y_free = 0u64;
    let mut p_free = 0u64;
    let mut x_cpu_free = 0u64;
    let mut now = 0u64;

    let mut flight: Vec<InFlight> = Vec::new();
    let mut completed = 0usize;
    let mut measure_start = 0u64;
    let mut x_busy_measured = 0u64;
    let mut words_measured = 0.0f64;
    let mut turn_sum_us = 0u64;
    let mut turn_count = 0u64;

    while completed < ROUNDS_TOTAL {
        // Launch rounds while desk has room and runner AHEAD has room.
        while flight.len() < ahead {
            let mut avail: Vec<(usize, usize)> = (0..chats)
                .filter(|&c| ready[c])
                .map(|c| {
                    let p = probs[(step[c] + c) % probs.len()];
                    let want = 1 + card_worth(p);
                    (c, want)
                })
                .collect();
            avail.sort_by_key(|&(c, _)| (last_piece[c], c));
            let Some(chosen) = rule.pick(&avail, flight.len(), chats) else { break };
            piece += 1;
            let total_rows: usize = chosen.iter().map(|&(_, r)| r).sum();
            let ([tx, ty, tp], put_x, hop) = staged_cost(chosen.len(), total_rows);
            // X's CPU thread submits launch-by-launch (`put_x`) once the order arrives from the desk.
            // If X's GPU is busy with an earlier round, `put_x` overlaps with it; otherwise X waits for `put_x`.
            let cpu_done = now.max(x_cpu_free) + put_x;
            x_cpu_free = cpu_done;
            let start_x = x_free.max(cpu_done);
            let end_x = start_x + tx;
            let start_y = y_free.max(end_x + hop);
            let end_y = start_y + ty;
            let start_p = p_free.max(end_y + hop);
            let end_p = start_p + tp;
            x_free = end_x;
            y_free = end_y;
            p_free = end_p;

            if completed >= WARMUP {
                x_busy_measured += tx;
            }
            for &(c, _) in &chosen {
                ready[c] = false;
                last_piece[c] = piece;
            }
            flight.push(InFlight { chats: chosen, done_p: end_p });
        }

        // Complete the earliest finishing round on P.
        let idx = flight.iter().enumerate().min_by_key(|(_, f)| f.done_p).unwrap().0;
        let done = flight.remove(idx);
        now = done.done_p;
        completed += 1;
        if completed == WARMUP {
            measure_start = now;
        }
        for (c, rows) in done.chats {
            let p = probs[(step[c] + c) % probs.len()];
            let w = expected_words(p, rows);
            if completed > WARMUP {
                words_measured += w;
                turn_sum_us += now - turn_start[c];
                turn_count += 1;
            }
            turn_start[c] = now;
            step[c] += 1;
            ready[c] = true;
        }
    }
    let elapsed = now - measure_start;
    StagedOut {
        words_per_s: words_measured * 1e6 / elapsed as f64,
        x_idle_pct: 100.0 * (elapsed.saturating_sub(x_busy_measured)) as f64 / elapsed as f64,
        mean_turn_ms: turn_sum_us as f64 / turn_count.max(1) as f64 / 1e3,
    }
}

fn print_staged_comparison() {
    // Calibrated to MEASURED `answers/many2-trace.txt` (run m12n3b, 1 Jan 2027, 12 V100, 32K):
    //   code: 4.50 w/r @ 5.6r solo, 3.44 w/r @ 4r paired -> 3c 1,046, 2+1+1 916, 2+2+2+2 1,164
    //   prose: 2.19 w/r @ 3.29r solo -> 3c 605, 2+1+1 573, 8c 756
    let code_meas = [0.76, 0.90, 0.92, 0.94];
    let prose_flat = [0.61];
    let prose_meas = [0.30, 0.50, 0.64, 0.78];
    let rules = [
        StagedRule::Old,
        StagedRule::Balanced3,
        StagedRule::DeskStep1,
        StagedRule::DeskTimed,
        StagedRule::DeskTimedCheap,
    ];
    println!("\nESTIMATE   12-card (3 boards X/Y/P, answers/rounds.txt times & measured words) sum of words/s (X idle %, mean turn ms):");
    for (label, probs) in [
        ("code measured (4.50w solo, 3.44w @ 4r)", &code_meas[..]),
        ("prose flat (2.18w @ 4r)", &prose_flat[..]),
        ("prose measured mix (2.19w @ 3.3r)", &prose_meas[..]),
    ] {
        println!("\n  {label}");
        print!("  chats");
        for r in rules {
            print!(" | {:>20}", r.name());
        }
        println!();
        for n in 1..=8 {
            print!("  {n:5}");
            for r in rules {
                let o = simulate_staged(r, n, probs);
                print!(" | {:6.0} ({:4.1}% {:4.1}ms)", o.words_per_s, o.x_idle_pct, o.mean_turn_ms);
            }
            println!();
        }
    }
}

fn print_beside_parts_comparison() {
    // 128K prompt read (31 chunks x 16 pieces = ~500 shared parts) beside 1, 2, 3, 6 writers.
    // Part timing from `crates/desk/tests/deepseek_time.rs` (12-card 3-board Overlap):
    // X piece = 16.8 ms, Y chunk (7 layers / 16 pieces -> ~11 ms/part avg), P assist answer = 9.0 ms.
    const PART_X: u64 = 16_800;
    const PART_Y: u64 = 11_000;
    const PART_P: u64 = 9_000;
    const PARTS: usize = 320;
    const ROW_COST_BESIDE: f64 = 0.02; // card's `ROW_BESIDE_PROMPT`

    let worth_beside = |p: f64| -> usize {
        let mut chain = 1.0;
        let mut tokens = 1.0;
        let mut best = 1.0 / (1.0 - 5.0 * ROW_COST_BESIDE);
        let mut n = 0;
        for i in 0..5 {
            chain *= p;
            tokens += chain;
            let rate = tokens / (1.0 - (4 - i) as f64 * ROW_COST_BESIDE);
            if rate > best {
                best = rate;
                n = i + 1;
            }
        }
        n
    };

    #[derive(Clone, Copy)]
    enum BesideMode {
        Solo,
        PackFit,
        PackAll,
        PackGain,
    }

    let sim_beside = |mode: BesideMode, writers: usize, probs: &[f64]| -> (f64, f64, f64) {
        let mut x_free = 0u64;
        let mut y_free = 0u64;
        let mut p_free = 0u64;
        let mut x_cpu_free = 0u64;
        let mut total_words = 0.0f64;
        let mut last_word = vec![0u64; writers];
        let mut max_pause = 0u64;

        let run_write = |group: &[(usize, usize)], now: u64, x_free: &mut u64, y_free: &mut u64, p_free: &mut u64, x_cpu: &mut u64| -> u64 {
            let total_r: usize = group.iter().map(|&(_, r)| r).sum();
            let ([tx, ty, tp], put_x, hop) = staged_cost(group.len(), total_r);
            let cpu = now.max(*x_cpu) + put_x;
            *x_cpu = cpu;
            let ex = (*x_free).max(cpu) + tx;
            let ey = (*y_free).max(ex + hop) + ty;
            let ep = (*p_free).max(ey + hop) + tp;
            *x_free = ex;
            *y_free = ey;
            *p_free = ep;
            ep
        };

        for part in 0..PARTS {
            // One part of the long prompt across X, Y, P.
            let px = x_free + PART_X;
            let py = y_free + PART_Y;
            let pp = p_free.max(px) + PART_P;
            x_free = px;
            y_free = py;
            p_free = pp;
            let part_done = px;

            // Build owed writers with their per-round probabilities and card solo widths (beside prompt).
            let mut owed: Vec<(usize, f64, usize)> = (0..writers)
                .map(|c| {
                    let p = probs[(part + c) % probs.len()];
                    (c, p, 1 + worth_beside(p))
                })
                .collect();
            // Shortest writer first (matches existing `beside_parts`).
            owed.sort_by_key(|&(_, _, w)| w);

            let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
            match mode {
                BesideMode::Solo => {
                    for (c, _, w) in owed {
                        groups.push(vec![(c, w)]);
                    }
                }
                BesideMode::PackFit => {
                    // Pack owed writers together only when their full wanted rows fit in <= 8 without cutting.
                    let mut used = vec![false; owed.len()];
                    for i in 0..owed.len() {
                        if used[i] { continue; }
                        used[i] = true;
                        let mut g = vec![(owed[i].0, owed[i].2)];
                        let mut sum = owed[i].2;
                        for j in (i + 1)..owed.len() {
                            if !used[j] && g.len() < 4 && sum + owed[j].2 <= 8 {
                                used[j] = true;
                                g.push((owed[j].0, owed[j].2));
                                sum += owed[j].2;
                            }
                        }
                        groups.push(g);
                    }
                }
                BesideMode::PackAll => {
                    // Always pack up to 4 writers into 8 rows (water-filling).
                    for chunk in owed.chunks(4) {
                        let k = chunk.len();
                        let mut rows = vec![1usize; k];
                        let mut left = 8 - k;
                        while left > 0 {
                            let mut gave = false;
                            for i in 0..k {
                                if left == 0 { break; }
                                if rows[i] < chunk[i].2 {
                                    rows[i] += 1;
                                    left -= 1;
                                    gave = true;
                                }
                            }
                            if !gave { break; }
                        }
                        groups.push((0..k).map(|i| (chunk[i].0, rows[i])).collect());
                    }
                }
                BesideMode::PackGain => {
                    // Pack writers into one round iff BOTH reader gains (shorter X+P time) AND writers gain
                    // (expected words / (PART_X + round_time) strictly beats separate solo rounds).
                    let times = DeepSeekV41::THREE_BOARD_TIMES;
                    let mut rem: Vec<(usize, f64, usize)> = owed;
                    while !rem.is_empty() {
                        let base = rem.remove(0);
                        let mut best_g = vec![(base.0, base.2)];
                        let mut best_take: Vec<usize> = vec![];
                        // Try adding 1..=3 partners from `rem` (preferring those whose rows fit or improve both).
                        let mut g = vec![base];
                        let mut idxs = Vec::new();
                        while g.len() < 4 && !rem.is_empty() {
                            // Try every remaining candidate and pick the one with best combined gain.
                            let mut cand_best: Option<(usize, Vec<usize>, f64)> = None;
                            let sep_words_cur: f64 = g.iter().map(|&(_, p, w)| expected_words(p, w)).sum();
                            let sep_us_cur: u64 = g.iter().map(|&(_, _, w)| u64::from(times.us(1, w))).sum();
                            for (pos, &cand) in rem.iter().enumerate() {
                                if idxs.contains(&pos) { continue; }
                                let mut trial = g.clone();
                                trial.push(cand);
                                let k = trial.len();
                                // Optimal greedy row allocation up to 8 rows.
                                let mut rows = vec![1usize; k];
                                let mut left = 8 - k;
                                while left > 0 {
                                    let mut best_j = None;
                                    let mut best_m = -1.0f64;
                                    for j in 0..k {
                                        if rows[j] < 6 {
                                            let m = trial[j].1.powi(rows[j] as i32);
                                            if m > best_m {
                                                best_m = m;
                                                best_j = Some(j);
                                            }
                                        }
                                    }
                                    let Some(j) = best_j else { break };
                                    rows[j] += 1;
                                    left -= 1;
                                }
                                let total_r: usize = rows.iter().sum();
                                let packed_us = u64::from(times.us(k, total_r));
                                let sep_us = sep_us_cur + u64::from(times.us(1, cand.2));
                                if packed_us >= sep_us { continue; }
                                let packed_w: f64 = (0..k).map(|j| expected_words(trial[j].1, rows[j])).sum();
                                let sep_w = sep_words_cur + expected_words(cand.1, cand.2);
                                let rate_packed = packed_w / (PART_X as f64 + packed_us as f64);
                                let rate_sep = sep_w / (PART_X as f64 + sep_us as f64);
                                if rate_packed > rate_sep && cand_best.as_ref().is_none_or(|b| rate_packed > b.2) {
                                    cand_best = Some((pos, rows, rate_packed));
                                }
                            }
                            let Some((pos, rows, _)) = cand_best else { break };
                            idxs.push(pos);
                            g.push(rem[pos]);
                            best_g = (0..g.len()).map(|j| (g[j].0, rows[j])).collect();
                            best_take = idxs.clone();
                        }
                        best_take.sort_unstable_by(|a, b| b.cmp(a));
                        for pos in best_take {
                            rem.remove(pos);
                        }
                        groups.push(best_g);
                    }
                }
            }

            for group in groups {
                let done_p = run_write(&group, part_done, &mut x_free, &mut y_free, &mut p_free, &mut x_cpu_free);
                for (c, rows) in group {
                    let p = probs[(part + c) % probs.len()];
                    total_words += expected_words(p, rows);
                    if part > 0 {
                        max_pause = max_pause.max(done_p - last_word[c]);
                    }
                    last_word[c] = done_p;
                }
            }
        }
        let elapsed_s = p_free as f64 / 1e6;
        // 320 parts ~ 20 chunks x 4,092 = 81,840 prompt words read.
        let read_w_s = (PARTS as f64 * 4092.0 / 16.0) / elapsed_s;
        let write_w_s = total_words / elapsed_s;
        (read_w_s, write_w_s, max_pause as f64 / 1e3)
    };

    let code = [0.943];
    let prose = [0.55];
    let prose_mix = [0.32, 0.54, 0.72, 0.88];
    let mixed = [0.943, 0.55];
    println!("\nESTIMATE   12-card long prompt read beside 1, 2, 3, 6 writers (reader w/s, writers sum w/s, max pause ms):");
    for (label, probs) in [
        ("code (0.943)", &code[..]),
        ("prose (0.55)", &prose[..]),
        ("prose mix", &prose_mix[..]),
        ("half code / half prose", &mixed[..]),
    ] {
        println!("\n  {label}");
        println!("  writers | {:>22} | {:>22} | {:>22} | {:>22}", "solo", "pack-fit", "pack-all", "pack-gain");
        for w in [1, 2, 3, 6] {
            print!("  {w:7}");
            for m in [BesideMode::Solo, BesideMode::PackFit, BesideMode::PackAll, BesideMode::PackGain] {
                let (r, wr, gap) = sim_beside(m, w, probs);
                print!(" | {:5.0}r {:4.0}w {:4.1}ms", r, wr, gap);
            }
            println!();
        }
    }
}

fn exl3_two_board_cost(chats: usize, rows: usize, cheap: bool) -> ([u64; 2], u64, u64) {
    // 1 chat: MEASURED `budget-x8.txt` [X, P] (2..6r).
    // 2..4 chats: P from `TWO_BOARD_EXL3_TIMES` (or cheaper +300 us/chat); X has 20 layers without drafter.
    let tp = if cheap && chats >= 2 {
        let base = [0u64, 7300, 8020, 8740][chats - 1];
        let expert_delta = if rows <= 4 { (rows - 2) as u64 * 420 } else { 840 + (rows - 4) as u64 * 540 };
        base + expert_delta - if chats == 3 { 420 } else if chats == 4 { 840 } else { 0 }
    } else {
        u64::from(DeepSeekV41::TWO_BOARD_EXL3_TIMES.us(chats, rows))
    };
    let tx = match chats {
        1 => [4950, 5442, 5991, 6431, 6981, 7211, 7750, 8290][rows - 1],
        _ => {
            let expert = if rows <= 4 { 2240 + (rows - 2) as u64 * 420 } else { 3080 + (rows - 4) as u64 * 540 };
            let per_chat = if cheap { 250 } else { 950 };
            2480 + expert + chats as u64 * per_chat
        }
    };
    let put_x = if chats == 1 { 100 } else { 1320 };
    ([tx, tp], put_x, 100)
}

fn print_two_board_exl3_comparison() {
    #[derive(Clone, Debug)]
    struct TwoBoardModel {
        inner: DeepSeekV41,
        max_rows: usize,
        times: Option<WriteTimes>,
    }
    impl Model for TwoBoardModel {
        type Memory = desk::Memory;
        type Proposal = Drafts;
        fn multi_write_rows(&self) -> usize { self.max_rows }
        fn write_times(&self) -> Option<&WriteTimes> { self.times.as_ref() }
        fn sizes(&self) -> Sizes { self.inner.sizes() }
        fn lag(&self) -> &[u8] { self.inner.lag() }
        fn lends(&self) -> bool { self.inner.lends() }
        fn next_chunk(&self, reading: &Reading) -> Cut { self.inner.next_chunk(reading) }
        fn unused(&self) -> Self::Memory { self.inner.unused() }
        fn begin(&self, m: &mut Self::Memory, s: Start, saved: Option<Self::Memory>) { self.inner.begin(m, s, saved) }
        fn ordered(&self, m: &mut Self::Memory, to: Pos, p: &std::sync::Arc<[Word]>) { self.inner.ordered(m, to, p) }
        fn pick_up(&self, m: &Self::Memory, r: Option<&desk::Record>, w: &[Word]) -> Option<Start> { self.inner.pick_up(m, r, w) }
        fn reach(&self) -> Rows { self.inner.reach() }
    }

    let cheap_times = WriteTimes {
        beat: [
            [6690, 7124, 7557, 7901,  8382,  8428,     0,     0],
            [   0, 7300, 7720, 8140,  8680,  9220,  9760, 10300],
            [   0,    0, 8020, 8440,  8980,  9520, 10060, 10600],
            [   0,    0,    0, 8740,  9280,  9820, 10360, 10900],
        ],
        way: [
            [11840, 12766, 13748, 14532, 15563, 15839,     0,     0],
            [    0, 12870, 13710, 14550, 15630, 16710, 17790, 18870],
            [    0,     0, 14260, 15100, 16180, 17260, 18340, 19420],
            [    0,     0,     0, 15650, 16730, 17810, 18890, 19970],
        ],
        part_us: 25_000,
    };
    let two_stages = || DeepSeekV41 {
        stages: vec![Layers { count: 20, full_ms: 30.0 }, Layers { count: 20, full_ms: 34.0 }],
        lag: vec![2],
        ending: Ending::Exact,
        lends: false,
    };
    let sim = |chats: usize, probs: &[f64], max_rows: usize, times: Option<WriteTimes>, cheap: bool| -> f64 {
        let model = TwoBoardModel { inner: two_stages(), max_rows, times };
        let mut desk = Desk::new(model, Settings { slots: chats as u8, longest: Pos(32_768), company_us: 0 });
        let mut ids = Vec::with_capacity(chats);
        for c in 0..chats {
            let prompt: std::sync::Arc<[Word]> = (0..32u32).map(|i| Word(1000 + (c as u32) * 100 + i)).collect();
            ids.push(
                desk.arrive(
                    Ask {
                        question: Question { prompt, most: Rows(30_000), ends: [].into(), draw: Draw::Greedy, more: None },
                        alone: false,
                        every_row: false,
                    },
                    Time(0),
                )
                .unwrap(),
            );
        }
        let make_drafts = |p: f64| -> Drafts {
            // Card worth on two boards uses row_cost = 0.08.
            let mut chain = 1.0f64;
            let mut tokens = 1.0f64;
            let mut best = 1.0 / (1.0 - 5.0 * 0.08);
            let mut kept = 0usize;
            for i in 0..5 {
                chain *= p;
                tokens += chain;
                let r = tokens / (1.0 - (4 - i) as f64 * 0.08);
                if r > best {
                    best = r;
                    kept = i + 1;
                }
            }
            let mut all = 1.0f64;
            let chances = (0..5)
                .map(|i| {
                    all *= p;
                    Chance::of_worth(all as f32, i < kept).unwrap()
                })
                .collect();
            Drafts { words: (0..5).map(|j| Word(500 + j)).collect(), parents: vec![], chances }
        };
        let mut warm = Vec::new();
        let mut ready = vec![false; chats];
        while ready.iter().any(|&r| !r) {
            while let Some(order) = desk.next(Time(0)) {
                warm.push(order);
            }
            let done = warm.remove(0);
            let said = done
                .answers()
                .iter()
                .map(|c| {
                    let i = ids.iter().position(|id| id == c).unwrap();
                    ready[i] = true;
                    Said { words: vec![Word(42)], logs: None, drafts: make_drafts(probs[i % probs.len()]) }
                })
                .collect();
            desk.done(done.piece(), said);
        }
        for done in warm {
            let said = done
                .answers()
                .iter()
                .map(|c| {
                    let i = ids.iter().position(|id| id == c).unwrap();
                    Said { words: vec![Word(42)], logs: None, drafts: make_drafts(probs[i % probs.len()]) }
                })
                .collect();
            desk.done(done.piece(), said);
        }

        let (mut x_free, mut p_free, mut x_cpu_free, mut now) = (0u64, 0u64, 0u64, 0u64);
        let mut step = vec![0usize; chats];
        let mut flight: Vec<(Order, u64)> = Vec::new();
        let (warmup, total) = (40usize, 260usize);
        let (mut completed, mut measure_start, mut words) = (0usize, 0u64, 0.0f64);
        while completed < total {
            while let Some(order) = desk.next(Time(now)) {
                let Order::Write { rounds, .. } = &order else { panic!("expected Write") };
                let rows: usize = rounds.iter().map(|r| r.rows.0 as usize).sum();
                let ([tx, tp], put_x, hop) = exl3_two_board_cost(rounds.len(), rows, cheap);
                let cpu_done = now.max(x_cpu_free) + put_x;
                x_cpu_free = cpu_done;
                let end_x = x_free.max(cpu_done) + tx;
                let end_p = p_free.max(end_x + hop) + tp;
                x_free = end_x;
                p_free = end_p;
                flight.push((order, end_p));
            }
            let idx = flight.iter().enumerate().min_by_key(|(_, (_, t))| *t).unwrap().0;
            let (done, end_p) = flight.remove(idx);
            now = end_p;
            completed += 1;
            if completed == warmup {
                measure_start = now;
            }
            let Order::Write { piece, rounds } = done else { unreachable!() };
            let mut said = Vec::with_capacity(rounds.len());
            for r in &rounds {
                let i = ids.iter().position(|&id| id == r.chat).unwrap();
                let p = probs[(step[i] + i) % probs.len()];
                if completed > warmup {
                    words += expected_words(p, r.rows.0 as usize);
                }
                step[i] += 1;
                said.push(Said { words: vec![Word(42)], logs: None, drafts: make_drafts(probs[(step[i] + i) % probs.len()]) });
            }
            desk.done(piece, said);
        }
        words * 1e6 / (now - measure_start) as f64
    };

    let code = [0.943];
    let prose = [0.677];
    println!("\nESTIMATE   8-card EXL3 (2 boards, crew_eight) words/s of all chats together (1 to 8 chats):");
    for (label, probs) in [("code (~5.2 w/r)", &code[..]), ("prose (~2.8 w/r)", &prose[..])] {
        println!("\n  {label}");
        println!("  chats |   solo |  timed | timed-cheap");
        for n in 1..=8 {
            let s = sim(n, probs, 1, None, false);
            let t = sim(n, probs, 8, Some(DeepSeekV41::TWO_BOARD_EXL3_TIMES), false);
            let c = sim(n, probs, 8, Some(cheap_times), true);
            println!("  {n:5} | {s:6.0} | {t:6.0} | {c:11.0}");
        }
    }
}

fn main() {
    print_staged_comparison();
    print_beside_parts_comparison();
    print_two_board_exl3_comparison();
    println!();
    for pages in [512, 640, 768, 1024] {
        let read = window_reads(pages);
        println!("window pages {pages}, rows read [repeat, append, edit 3072, edit 2048] {read:?}, total {}", read.iter().sum::<u32>());
    }
    println!("ESTIMATE   words/s over elapsed time and sum of stream rates after each first word.");
    println!("First word and worst writer gap in ms. The stream sum ignores time in line.");
    println!("workload     rule        words/s    stream sum   mean first  max first     gap  mixed passes");
    let report = |label: &str, jobs: &[Job]| {
        for policy in [Policy::Fifo, Policy::Separate, Policy::Bounded, Policy::Mixed] {
            let out = simulate(policy, jobs);
            let rate = 1e6 * f64::from(out.words) / out.elapsed as f64;
            let mean = out.first_sum as f64 / jobs.len() as f64 / 1e3;
            println!(
                "{label:12} {:10} {rate:8.1} {:13.1} {mean:12.1} {:10.1} {:8.1} {:6}",
                format!("{policy:?}"),
                out.streams_per_s,
                out.first as f64 / 1e3,
                out.gap as f64 / 1e3,
                out.mixed_passes
            );
        }
    };
    for n in [2, 4, 8, 16] {
        report(&format!("{n} warm"), &together(n));
    }
    report("arrivals", &arrival());
    println!("ESTIMATE   16 open questions, 4,000 cold prompt rows each, stop at word 400. Waits in ms.");
    println!("Starts count distinct chats before the first word and before the first answer ends.");
    println!("table    common pages  hold   before word   before end  put back   writers    words/s  worst first   writer gap");
    for (table, family) in [("Grouped", Muse::Grouped), ("Eight", Muse::Eight)] {
        for pages in [68_037, 4_000] {
            for (name, ahead) in [("full", Rows(u32::MAX)), ("1024", Settings::DEFAULT_AHEAD), ("64", Rows(64))] {
                let s = pressure(family, pages, ahead);
                println!(
                    "{table:8} {pages:12}  {name:4} {:13} {:12} {:9} {:9} {:10.2} {:12.0} {:12.0}",
                    s.initial, s.before_finish, s.put_back, s.writers_back,
                    1e6 * f64::from(s.words) / s.elapsed as f64, s.first as f64 / 1e3, s.gap as f64 / 1e3
                );
            }
        }
    }
}
