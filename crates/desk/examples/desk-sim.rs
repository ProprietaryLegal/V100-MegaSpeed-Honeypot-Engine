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

fn main() {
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
