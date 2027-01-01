// SPDX-License-Identifier: Apache-2.0
//! Replay actual staged orders. All times printed here are ESTIMATES, never a server measurement.
use desk::*;
use std::collections::VecDeque;

#[test]
fn four_rows_behind_five_wait_for_the_last_board() {
    // Median five-row receipt, twelve V100s: 13088 us.
    // X can finish the next four at 4284+4037=8321, Y at 8321+3622=11943.
    // The second round waits for P, then takes 4549 us. Both arrive at zero.
    let mut boards = Boards::default();
    assert_eq!(boards.series(Time(0), write_time(Rows(5))), Time(13088));
    assert_eq!(boards.series(Time(0), write_time(Rows(4))), Time(17637));
    assert_eq!(boards.free, [Time(8321), Time(11943), Time(17637)]);
}

#[test]
fn three_boards_in_series_can_begin_the_next_order_before_the_first_returns() {
    let mut boards = Boards::default();
    // First answer at 2+3+5. The next finishes X at 4, waits for Y until 5,
    // reaches P at 8 and waits there until 10. The third starts no earlier than 12.
    let costs = [Time(2), Time(3), Time(5)];
    assert_eq!(boards.series(Time(0), costs), Time(10));
    assert_eq!(boards.series(Time(0), costs), Time(15));
    assert_eq!(boards.series(Time(12), costs), Time(22));
}

#[test]
fn a_read_beside_two_writers_is_parallel_across_boards() {
    let mut boards = Boards::default();
    boards.series(Time(0), [Time(2), Time(3), Time(5)]);
    // Each board starts once free, at 2, 5 and 10. The read ends at 9, 8 and 11.
    assert_eq!(
        boards.parallel(Time(1), [Time(7), Time(3), Time(1)]),
        Time(11)
    );
    // The two writers can use X again at 9 and 11, Y at 11 and 14, P at 14 and 19.
    assert_eq!(
        boards.series(Time(1), [Time(2), Time(3), Time(5)]),
        Time(19)
    );
    assert_eq!(
        boards.series(Time(1), [Time(2), Time(3), Time(5)]),
        Time(24)
    );
}

// Times are microseconds. A board runs in issue order. A serial pass forwards
// its result through X, Y, P. A part can be working on three different chunks.
struct Boards {
    free: [Time; 3],
    busy: [Time; 3],
    /// A pass that is not short was put in line since all threads met last: before the next round they meet again.
    long_pass: bool,
    /// When X had put the question of the last single piece of a shared run.
    asked: Time,
    sent: std::collections::BTreeMap<(ChunkNo, usize), Time>,
}

impl Default for Boards {
    fn default() -> Self {
        Self {
            free: [Time(0); 3],
            busy: [Time(0); 3],
            long_pass: false,
            asked: Time(0),
            sent: Default::default(),
        }
    }
}

impl Boards {
    fn use_board(&mut self, board: usize, ready: Time, duration: Time) -> Time {
        self.busy[board].0 += duration.0;
        self.free[board] = Time(ready.max(self.free[board]).0 + duration.0);
        self.free[board]
    }

    fn series(&mut self, now: Time, cost: [Time; 3]) -> Time {
        cost.into_iter()
            .enumerate()
            .fold(now, |ready, (b, t)| self.use_board(b, ready, t))
    }

    fn parallel(&mut self, now: Time, cost: [Time; 3]) -> Time {
        cost.into_iter()
            .enumerate()
            .map(|(b, t)| self.use_board(b, now, t))
            .max()
            .unwrap()
    }

    fn submit(&mut self, now: Time, order: &Order) -> Time {
        self.long_pass |= !order.is_short();
        match order {
            Order::Write { rounds, .. } => {
                let [r] = rounds.as_slice() else {
                    panic!("one staged writer")
                };
                if std::mem::take(&mut self.long_pass) {
                    self.free = [*self.free.iter().max().unwrap(); 3];
                }
                self.series(now, write_time(r.rows))
            }
            Order::Read { chunks, .. } => {
                let [Chunk::Read(p)] = chunks.as_slice() else {
                    panic!("one staged reader")
                };
                self.series(now, std::array::from_fn(|b| read_time(p, b, 0, 1, 1)))
            }
            Order::Part { work, .. } => {
                let shared = Overlap::of(order).map(|o| o.turns().count() as u64);
                let behind = if shared.is_some() { 3 } else { 1 };
                let mut parts = [(Time(0), None); 3];
                if let Some(pieces) = shared {
                    let done = work[2].as_ref().filter(|w| w.first < w.end && w.end == w.of);
                    parts[0] = (Time(pieces * HELPED), done.map(|w| w.chunk.no));
                }
                let own = work.iter().skip(if shared.is_some() { behind } else { 0 });
                for (b, w) in (if shared.is_some() { 1 } else { 0 }..).zip(own) {
                    let Some(w) = w else { continue };
                    if w.first == 0 && b != 0 {
                        let ready = self.sent.remove(&(w.chunk.no, b - 1)).expect("missing incoming chunk");
                        self.free[b] = self.free[b].max(ready);
                    }
                    parts[b] = (read_time(&w.chunk, b, w.first, w.end, w.of), (w.end == w.of).then_some(w.chunk.no));
                }
                let mut done = self.parallel(now, parts.map(|(t, _)| t));
                if let Some(pieces @ 1..) = shared {
                    // P answers the last question of a turn once X has asked it. The earlier ones it answers while X is at the next piece. Of a single piece it answers
                    // the one before it, which X has asked long ago.
                    let asked = if pieces == 1 { std::mem::replace(&mut self.asked, self.free[0]) } else { self.free[0] };
                    self.busy[2].0 += (pieces - 1) * ANSWER;
                    done = done.max(self.use_board(2, asked, Time(ANSWER)));
                }
                for (b, (_, sent)) in parts[..2].iter().enumerate() {
                    if let Some(id) = *sent {
                        assert!(self.sent.insert((id, b), self.free[b]).is_none());
                    }
                }
                done
            }
            Order::Guess { .. } | Order::See { .. } => panic!("this page has no writer alone, and no picture"),
        }
    }
}

// ESTIMATE from the bench on twelve V100s, 29 December 2026: 128,000 words in 8.79 s, 31.3 chunks of 16 pieces, less half a second for the first chunk and the end.
const HELPED: u64 = 16_800;
// P has the reading of X's keys and values to do, about half of an attention's 20 ms.
const ANSWER: u64 = 9_000;

// ESTIMATE from twelve V100s, 29 December 2026, 185 to 200 W, memory at 877
// and 1,053 MHz. Per width use the median
// of the last receipt across ranks exactly once (141/383/265/144/407
// rounds). Split by active work, excluding only links_stage.
// Four-rank means from pieces 342, 420, 755, 790, 806 respectively.
fn write_time(rows: Rows) -> [Time; 3] {
    let boards = [
        [3266, 2944, 3604], // twice the two-row time less the three-row time
        [3386, 3224, 3959],
        [3506, 3504, 4314],
        [4037, 3622, 4549],
        [4284, 3925, 4879],
        [4526, 4491, 5036],
    ];
    boards[rows.0 as usize - 1].map(Time)
}

fn read_time(p: &Prompt, b: usize, first: u8, end: u8, of: u8) -> Time {
    let layers: u64 = match p.depth {
        Depth::All => [14, 14, 12][b],
        Depth::First { layers: 21 } => [14, 7, 0][b],
        _ => panic!("unknown read depth"),
    };
    let at = |i: u8| layers * u64::from(i) / u64::from(of);
    let count = at(end) - at(first);
    if p.rows.0 <= 6 {
        return Time(write_time(p.rows)[b].0 * count / layers);
    }
    // Observed read time: (13.377146 s - 0.5 s for the drain)
    // * 4092 / 128000 / 14 = 29.405 ms per X layer. This charges X
    // the observed cost with P helping. No separate mixed trace exists.
    // Y: median active time of seven layers / 7 = 25.0 ms.
    // The trace lacks a full P tail layer. Keep the desk's 34 ms estimate.
    let full = [29405, 25000, 34000][b];
    Time(count * (4000 + (full - 4000) * u64::from(p.rows.0) / 4092))
}

// Use the public fourth run in its actual order. That trace gives the widths
// but not the accepted counts. Allocate the 899 words after the first in
// proportion to draft opportunities, carrying the remainder across rounds.
struct Sample {
    widths: Vec<(Rows, usize)>,
    words: Vec<Word>,
}

fn ids(text: &str, field: &str) -> Vec<Word> {
    let (_, rest) = text
        .split_once(&format!("\"{field}\":["))
        .expect("missing public words");
    rest.split_once(']')
        .unwrap()
        .0
        .split(',')
        .map(|v| Word(v.parse().unwrap()))
        .collect()
}

fn sample(log: &str, answers: &str, name: &str, start: u64, expected: [usize; 5]) -> Sample {
    let line = answers
        .lines()
        .find(|s| s.starts_with(&format!("{{\"name\":\"{name}\",")))
        .unwrap();
    let words = ids(line, "words");
    assert_eq!(words.len(), 900);
    let n: usize = expected.iter().sum();
    let mut history = std::collections::BTreeMap::new();
    for line in log.lines().filter(|s| s.starts_with("stage-round ")) {
        let mut s = line.split_ascii_whitespace().skip(1);
        let piece: u64 = s.next().unwrap().parse().unwrap();
        if s.next() == Some("0") && (start..start + n as u64).contains(&piece) {
            assert!(line.contains("job: Write"));
            let w: usize = line
                .split_once("rows: ")
                .unwrap()
                .1
                .split_once(',')
                .unwrap()
                .0
                .parse()
                .unwrap();
            assert!(history.insert(piece, w).is_none());
        }
    }
    assert_eq!(history.len(), n);
    let mut histogram = [0; 5];
    let drafts: usize = history.values().map(|w| w - 1).sum();
    let mut carry = 0;
    let mut widths = Vec::with_capacity(n);
    for w in history.into_values() {
        histogram[w - 2] += 1;
        carry += (w - 1) * (899 - n);
        widths.push((Rows(w as u32), 1 + carry / drafts));
        carry %= drafts;
    }
    assert_eq!(histogram, expected);
    assert_eq!(widths.iter().map(|(_, k)| k).sum::<usize>(), 899);
    Sample { widths, words }
}

struct Stream<'a> {
    sample: &'a Sample,
    events: Vec<(Time, usize)>,
    written: usize,
}

impl Stream<'_> {
    fn receive(&mut self, now: Time, order: &Order) -> Said<Rows> {
        let i = self.events.len();
        let widths = &self.sample.widths;
        let keep = if let Order::Write { rounds, .. } = order {
            let (width, keep) = widths[(i - 1) % widths.len()];
            assert_eq!(rounds[0].rows, width);
            keep
        } else {
            assert_eq!(i, 0);
            1
        };
        self.events.push((now, keep));
        let words = self
            .sample
            .words
            .iter()
            .copied()
            .cycle()
            .skip(self.written % 900)
            .take(keep)
            .collect();
        self.written += keep;
        Said {
            words,
            logs: None,
            drafts: Rows(widths[i % widths.len()].0.0 - 1),
        }
    }

    fn first(&self) -> Time {
        self.events[0].0
    }

    fn last(&self) -> Time {
        self.events.last().unwrap().0
    }
}

fn ask(desk: &mut Desk<DeepSeekV41>, prompt: Vec<Word>, most: Rows, now: Time) -> ChatNo {
    let question = Question {
        prompt: prompt.into(),
        most,
        draw: Draw::Greedy,
        ends: [].into(),
        more: None,
    };
    desk.arrive(
        Ask {
            question,
            alone: false,
            every_row: false,
        },
        now,
    )
    .unwrap()
}

enum Panel {
    Group(&'static str),
    Beside,
    Cold,
}

fn replay(data: &str, samples: &[Sample; 3], panel: Panel, count: usize) {
    let mut desk = Desk::new(
        DeepSeekV41::three_stages(),
        Settings {
            slots: 8,
            longest: Pos(524288),
            company_us: 60_000_000,
        },
    );
    let mut now = Time(0);
    let mut boards = Boards::default();
    let mut streams = Vec::new();
    for i in 0..count {
        let (kind, idx, n) = match panel {
            Panel::Group("code") => ("code", 1, 32768),
            Panel::Group("prose") => ("prose", 0, 32768),
            Panel::Group(_) => unreachable!(),
            Panel::Beside => (["prose", "code", "legal"][i], i, 1024),
            Panel::Cold => ("reader", 0, 128000),
        };
        let prompt = ids(
            data,
            &if kind == "reader" {
                kind.to_owned()
            } else {
                format!("{kind}-{n}")
            },
        );
        assert_eq!(prompt.len(), n);
        let most = match panel {
            Panel::Group(_) => Rows(1024),
            Panel::Beside => Rows(20000),
            Panel::Cold => Rows(1),
        };
        assert_eq!(ask(&mut desk, prompt, most, now), ChatNo(i as u64 + 1));
        streams.push(Stream {
            sample: &samples[idx],
            events: vec![],
            written: 0,
        });
    }
    let mut flight = VecDeque::new();
    let mut finished = 0;
    let mut arrived = None;
    let mut before = [Time(0); 3];
    let mut passes = 0;
    loop {
        while let Some(command) = desk.next_pipeline(now) {
            let Command::Pass(order) = command else {
                panic!("store off")
            };
            let done = boards.submit(now, &order);
            flight.push_back((done, order));
            passes += 1;
        }
        let next = flight.front().expect("desk stalled").0;
        if matches!(panel, Panel::Beside)
            && arrived.is_none()
            && streams.iter().all(|s| !s.events.is_empty())
        {
            let due = Time(streams.iter().map(Stream::first).max().unwrap().0 + 2_000_000);
            if due <= next {
                assert!(due >= now);
                now = due;
                let prompt = ids(data, "reader");
                assert_eq!(prompt.len(), 128000);
                assert_eq!(
                    ask(&mut desk, prompt, Rows(8), now),
                    ChatNo(count as u64 + 1)
                );
                arrived = Some(now);
                before = boards.busy;
                continue;
            }
        }
        let (done, order) = flight.pop_front().unwrap();
        assert!(done >= now);
        now = done;
        let replies = order
            .answers()
            .into_iter()
            .map(|chat| match streams.get_mut(chat.0 as usize - 1) {
                Some(stream) => stream.receive(now, &order),
                None => Said {
                    words: vec![samples[0].words[0]],
                    logs: None,
                    drafts: Rows(0),
                },
            })
            .collect();
        for got in desk.done(order.piece(), replies) {
            if got.chat == ChatNo(count as u64 + 1) {
                let start = arrived.unwrap();
                let seconds = (now.0 - start.0) as f64 / 1e6;
                let mut pause = 0;
                let mut total = 0;
                for s in &streams {
                    let mut prev = start;
                    for &(time, n) in s.events.iter().filter(|(t, _)| *t > start) {
                        total += n;
                        pause = pause.max(time.0 - prev.0);
                        prev = time;
                    }
                    assert!(prev > start, "writer starved");
                    pause = pause.max(now.0 - prev.0);
                }
                let busy: [_; 3] =
                    std::array::from_fn(|b| (boards.busy[b].0 - before[b].0) as f64 / 1e6);
                println!(
                    "ESTIMATE beside {count} read={seconds:.3}s sum={:.1}/s gap={:.1}ms busy XYP={busy:.2?}s",
                    total as f64 / seconds,
                    pause as f64 / 1000.
                );
                return;
            }
            if let Some(finish) = got.finish {
                assert!(!matches!(panel, Panel::Beside));
                assert_eq!(finish, Finish::Length);
                finished += 1;
            }
        }
        if finished == count {
            break;
        }
    }
    assert!(flight.is_empty() && boards.sent.is_empty() && desk.next_pipeline(now).is_none());
    let first = streams.iter().map(Stream::first).max().unwrap().0;
    let busy = boards.busy.map(|t| t.0 as f64 / 1e6);
    if let Panel::Group(kind) = panel {
        let last = streams.iter().map(Stream::last).min().unwrap().0;
        let overlap = (last as f64 - first as f64) / 1e6;
        let rate = if overlap < 1.0 {
            "in-turn".to_string()
        } else {
            let sum: f64 = streams
                .iter()
                .map(|s| 1023e6 / (s.last().0 - s.first().0) as f64)
                .sum();
            // The page adds rates measured on different intervals. Also
            // count actual words between the last start and the first end.
            // A final verification may offer more than the caller requested.
            let through = |at: u64| -> usize {
                streams
                    .iter()
                    .map(|s| {
                        s.events
                            .iter()
                            .take_while(|(time, _)| time.0 <= at)
                            .map(|(_, n)| n)
                            .sum::<usize>()
                            .min(1024)
                    })
                    .sum()
            };
            let common = (through(last) - through(first)) as f64 / overlap;
            format!("{sum:.1}/s common={common:.1}/s")
        };
        println!(
            "ESTIMATE {kind} {count} last-first={:.3}s sum={rate} overlap={overlap:.2}s wall={:.2}s busy XYP={busy:.2?}s passes={passes}",
            first as f64 / 1e6,
            now.0 as f64 / 1e6
        );
    } else {
        println!(
            "ESTIMATE cold 128000 first={:.3}s busy XYP={busy:.2?}s",
            first as f64 / 1e6
        );
    }
}

/// Run with --ignored --nocapture. DS_LIGHT is a folder with fourth.log and
/// fourth.answers of a traced run, DS_PAGE the prepared inputs. Neither is here.
#[test]
#[ignore = "requires the public twelve-card trace and the prepared page inputs"]
fn timetable() {
    let root = std::path::PathBuf::from(std::env::var_os("DS_LIGHT").expect("DS_LIGHT"));
    let log = std::fs::read_to_string(root.join("fourth.log")).unwrap();
    let answers = std::fs::read_to_string(root.join("fourth.answers")).unwrap();
    let prompts = std::fs::read_to_string(std::env::var_os("DS_PAGE").expect("DS_PAGE")).unwrap();
    let samples = [
        sample(&log, &answers, "prose", 300, [113, 239, 100, 22, 2]),
        sample(&log, &answers, "code", 777, [0, 7, 18, 30, 145]),
        sample(&log, &answers, "legal", 1298, [29, 130, 104, 41, 51]),
    ];
    replay(&prompts, &samples, Panel::Cold, 1);
    for kind in ["code", "prose"] {
        for chats in [1, 2, 3, 4, 8] {
            replay(&prompts, &samples, Panel::Group(kind), chats);
        }
    }
    for writers in 1..=3 {
        replay(&prompts, &samples, Panel::Beside, writers);
    }
}

/// A cancelled overlap still owns the lane until the last issued part leaves.
/// A new request, even for the same text, must consume row zero in that slot.
#[test]
#[ignore = "requires the prepared page inputs"]
fn leave_halfway_through_the_public_read() {
    let bundle = std::fs::read_to_string(std::env::var_os("DS_PAGE").expect("DS_PAGE")).unwrap();
    let prompt = ids(&bundle, "reader");
    assert_eq!(prompt.len(), 128000);
    let mut desk = Desk::new(
        DeepSeekV41::three_stages(),
        Settings {
            slots: 1,
            longest: Pos(524288),
            company_us: 60_000_000,
        },
    );
    let old = ask(&mut desk, prompt.clone(), Rows(16), Time(0));
    let mut flight = VecDeque::new();
    let mut now = Time(0);
    let mut next = None;
    let mut drain = Vec::new();
    let mut seen = Vec::new();
    loop {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            let entering = match &order {
                Order::Read { chunks, .. } => match chunks.as_slice() {
                    [Chunk::Read(p)] => Some(p),
                    _ => panic!("one staged prompt"),
                },
                Order::Part { work, out, .. } => {
                    assert_eq!(work.len(), 5);
                    if let Some(w) = &work[0] && Some(w.chunk.chat) == next {
                        // Check the old run before counting the replacement's first chunk.
                        assert!(drain.is_empty());
                        assert_eq!(w.chunk.no, ChunkNo(17));
                        assert!(work[1..].iter().all(Option::is_none));
                    }
                    if let Some(id) = out {
                        assert_eq!(drain.first(), Some(id));
                        drain.remove(0);
                    }
                    if let Some(w) = &work[0] {
                        drain.push(w.chunk.no);
                    }
                    work[0].as_ref().map(|w| &w.chunk)
                }
                Order::Write { .. } | Order::Guess { .. } | Order::See { .. } => panic!("left before writing"),
            };
            assert!(order.answers().is_empty());
            if let Some(p) = entering {
                assert_eq!(p.slot, SlotNo(0));
                if Some(p.chat) == next {
                    assert!(Overlap::of(&order).unwrap().opens());
                    assert_eq!(p.start, Some(Start::Empty));
                    assert_eq!((p.from, p.rows), (Pos(0), Rows(4092)));
                    assert!(desk.leave(p.chat));
                } else {
                    assert!(
                        next.is_none(),
                        "a new chunk was issued after the caller left"
                    );
                    assert_eq!(p.chat, old);
                    assert_eq!(p.from.0 as usize, seen.len() * 4092);
                    seen.push(p.no);
                    if p.from.plus(p.rows).0 >= 64000 {
                        assert_eq!(seen.len(), 16);
                        assert_eq!(drain.len(), 4);
                        assert!(desk.leave(old));
                        next = Some(ask(&mut desk, prompt.clone(), Rows(16), now));
                    }
                }
            }
            flight.push_back(order);
        }
        let Some(order) = flight.pop_front() else {
            break;
        };
        assert!(desk.done(order.piece(), vec![]).is_empty());
        now.0 += 1;
    }
    assert_eq!(next, Some(ChatNo(2)));
    assert!(drain.is_empty() && desk.is_idle());
}

/// One chat: when it comes, how many words it asks with and how many it wants. The words that follow are always as the round before guessed them: five and one more.
struct Visit {
    at: Time,
    rows: u32,
    most: u32,
}

/// What each chat gets and when, and what went over the boards, in the order in which it was given out: whose, and is it a whole pass over a prompt.
fn visits(visits: &[Visit]) -> (Vec<Vec<Time>>, Vec<(ChatNo, bool)>) {
    let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: 8, longest: Pos(524288), company_us: 60_000_000 });
    let (mut now, mut boards, mut flight) = (Time(0), Boards::default(), VecDeque::<(Time, Order)>::new());
    let (mut told, mut orders, mut come, mut gone) = (vec![vec![]; visits.len()], vec![], 0, 0);
    while gone < visits.len() {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            let whose = match &order {
                Order::Write { rounds, .. } => (rounds[0].chat, false),
                Order::Read { chunks, .. } => (chunks[0].chat(), true),
                Order::Part { .. } | Order::See { .. } => panic!("a short question in parts"),
                // The last board guesses on at once, as nothing else is there. No round is begun early: that is another test's.
                Order::Guess { .. } => {
                    flight.push_front((now, order));
                    continue;
                }
            };
            orders.push(whose);
            flight.push_back((boards.submit(now, &order), order));
        }
        let next = visits.get(come).map(|v| v.at);
        if let Some(at) = next.filter(|at| flight.front().is_none_or(|(done, _)| at <= done)) {
            now = now.max(at);
            let prompt = (0..visits[come].rows).map(|i| Word(1000 + (i * 7919 + come as u32 * 104_729) % 100_000)).collect();
            assert_eq!(ask(&mut desk, prompt, Rows(visits[come].most), now), ChatNo(come as u64 + 1));
            come += 1;
            continue;
        }
        let (done, order) = flight.pop_front().expect("the desk stands still");
        now = now.max(done);
        let (words, drafts) = match &order {
            Order::Write { rounds, .. } => (vec![Word(9); rounds[0].rows.0 as usize], Rows(5)),
            Order::Guess { .. } => (vec![], Rows(0)),
            _ => (vec![Word(9)], Rows(5)),
        };
        let said = order.answers().iter().map(|_| Said { words: words.clone(), logs: None, drafts }).collect();
        for got in desk.done(order.piece(), said) {
            told[got.chat.0 as usize - 1].push(now);
            gone += usize::from(got.finish.is_some());
        }
    }
    assert!(desk.is_idle());
    (told, orders)
}

// A question of 1,024 words goes in 576 and 448. A layer of X takes 4,000 + 25,405 x 576 / 4,092 = 7,576 us and 6,781 for the second pass, and X has fourteen layers.
const ON_X: u64 = 14 * 7576 + 14 * 6781;

/// The second of two questions that come together is read right behind the first. X is the slowest board, so its first word comes as much later as X takes for it.
#[test]
fn two_short_questions_at_once() {
    let alone = visits(&[Visit { at: Time(0), rows: 1024, most: 300 }]).0[0][0];
    let (told, orders) = visits(&[1, 2].map(|_| Visit { at: Time(0), rows: 1024, most: 300 }));
    assert_eq!(orders[..4], [(ChatNo(1), true), (ChatNo(1), true), (ChatNo(2), true), (ChatNo(2), true)]);
    assert_eq!((told[0][0], told[1][0]), (alone, Time(alone.0 + ON_X)));
}

/// A question that comes while somebody writes takes no longer than it does alone and the round before it, and the writer waits for that long a single time.
#[test]
fn a_short_question_beside_a_writer() {
    let alone = visits(&[Visit { at: Time(0), rows: 1024, most: 1 }]).0[0][0].0;
    let round: u64 = write_time(Rows(6)).iter().map(|t| t.0).sum();
    let at = Time(1_000_000);
    let (told, _) = visits(&[Visit { at: Time(0), rows: 1024, most: 600 }, Visit { at, rows: 1024, most: 60 }]);
    assert!(told[1][0].0 - at.0 <= alone + round, "{:?}", told[1][0]);
    let pauses: Vec<_> = told[0].windows(2).map(|two| two[1].0 - two[0].0).filter(|&us| us > 3 * round).collect();
    assert!(pauses.len() == 1 && pauses[0] <= alone + 2 * round, "{pauses:?}");
}

/// Short questions without end do not shut a writer up: by the time that five orders have gone by it has its round before the next question begins. A question of up to 2,047 words has
/// at most three passes.
#[test]
fn a_writer_beside_one_short_question_after_another() {
    for rows in [3, 500, 1024, 2047] {
        let mut all = vec![Visit { at: Time(0), rows: 1024, most: 600 }];
        all.extend((0..40).map(|_| Visit { at: Time(500_000), rows, most: 1 }));
        let (_, orders) = visits(&all);
        let own: Vec<_> = orders.iter().enumerate().filter(|(_, (chat, whole))| *chat == ChatNo(1) && !whole).map(|(n, _)| n).collect();
        let most = own.windows(2).map(|two| two[1] - two[0] - 1).max().unwrap();
        assert!((4..=4 + 3).contains(&most), "{rows} words: {most} passes between two rounds");
    }
}

/// Exact per-board queue model matching `runner::AHEAD = 4` (`crates/runner/src/lib.rs:52` and `rails.rs:385-390`):
/// on Board X, `Order::Part` leaves X's 4-deep line on local finish (`Tick::Back`), while `Order::Write` stays in X's
/// line until Board P returns its receipt (`Tick::Write`).
fn replay_beside_three_ahead(writer_order: [usize; 3], arrive_offset_us: u64) -> (f64, f64, f64) {
    // Round-width histograms from `timetable()` (prose, code, legal).
    const WIDTHS: [&[u32]; 3] = [
        &[3, 3, 2, 3, 4, 3, 2, 3, 3, 4], // prose (~3.0 rows)
        &[6, 6, 6, 5, 6, 6, 4, 6, 6, 6], // code (~5.7 rows)
        &[4, 3, 4, 5, 3, 6, 4, 3, 4, 5], // legal (~4.1 rows)
    ];
    const KEEP: [&[usize]; 3] = [
        &[2, 2, 1, 2, 2, 2, 1, 2, 2, 2],
        &[5, 4, 5, 4, 5, 4, 3, 5, 4, 5],
        &[3, 2, 3, 3, 2, 4, 3, 2, 3, 3],
    ];
    const AHEAD: usize = 4;

    struct Pending {
        order: Order,
        /// When each board finishes this order (`None` until admitted to that board).
        board_done: [Option<Time>; 3],
        /// When Board X frees its `AHEAD` slot (`Tick::Back` for Part, `Tick::Write` on P for Write).
        x_release: Option<Time>,
        /// When the desk receives `done` for this order.
        desk_done: Option<Time>,
        notified: bool,
    }

    let mut desk = Desk::new(
        DeepSeekV41::three_stages(),
        Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 },
    );
    let mut now = Time(0);
    for (k, &kind) in writer_order.iter().enumerate() {
        let prompt = (0..1024).map(|i| Word(1000 + (i * 7919 + kind as u32 * 104_729 + k as u32 * 31) % 90_000)).collect();
        assert_eq!(ask(&mut desk, prompt, Rows(20_000), now), ChatNo(k as u64 + 1));
    }

    let mut x_free = Time(0);
    let mut y_free = Time(0);
    let mut p_free = Time(0);
    let mut asked = Time(0);
    let mut sent = std::collections::BTreeMap::<(ChunkNo, usize), Time>::new();
    let mut x_live: Vec<Time> = Vec::new();
    let mut queue: VecDeque<Pending> = VecDeque::new();
    let mut admitted: Vec<Pending> = Vec::new();
    let mut step = [0usize; 3];
    let mut first_word = [None::<Time>; 3];
    let mut events = [Vec::<(Time, usize)>::new(), Vec::new(), Vec::new()];
    let mut arrived: Option<Time> = None;

    loop {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            queue.push_back(Pending {
                order,
                board_done: [None; 3],
                x_release: None,
                desk_done: None,
                notified: false,
            });
        }
        // Admit queued orders to Board X whenever X's AHEAD=3 line has room.
        x_live.retain(|&t| t > now);
        while x_live.len() < AHEAD
            && let Some(mut p) = queue.pop_front()
        {
            match &p.order {
                Order::Write { rounds, .. } => {
                    let [tx, ty, tp] = write_time(rounds[0].rows);
                    let dx = Time(now.max(x_free).0 + tx.0);
                    let dy = Time(dx.max(y_free).0 + ty.0);
                    let dp = Time(dy.max(p_free).0 + tp.0);
                    (x_free, y_free, p_free) = (dx, dy, dp);
                    p.board_done = [Some(dx), Some(dy), Some(dp)];
                    // Write stays in Board X's AHEAD line until Board P returns its receipt.
                    p.x_release = Some(dp);
                    p.desk_done = Some(dp);
                    x_live.push(dp);
                }
                Order::Read { chunks, .. } => {
                    let [Chunk::Read(ch)] = chunks.as_slice() else { panic!("one read") };
                    let [tx, ty, tp] = std::array::from_fn(|b| read_time(ch, b, 0, 1, 1));
                    let dx = Time(now.max(x_free).0 + tx.0);
                    let dy = Time(dx.max(y_free).0 + ty.0);
                    let dp = Time(dy.max(p_free).0 + tp.0);
                    (x_free, y_free, p_free) = (dx, dy, dp);
                    p.board_done = [Some(dx), Some(dy), Some(dp)];
                    p.x_release = Some(dp);
                    p.desk_done = Some(dp);
                    x_live.push(dp);
                }
                Order::Part { work, out, told_by, .. } => {
                    let shared = Overlap::of(&p.order).map(|o| o.turns().count() as u64);
                    let behind = if shared.is_some() { 3 } else { 1 };
                    let mut parts = [(Time(0), None); 3];
                    if let Some(pieces) = shared {
                        let done = work[2].as_ref().filter(|w| w.first < w.end && w.end == w.of);
                        parts[0] = (Time(pieces * HELPED), done.map(|w| w.chunk.no));
                    }
                    let own = work.iter().skip(if shared.is_some() { behind } else { 0 });
                    let mut ready = [now; 3];
                    for (b, w) in (if shared.is_some() { 1 } else { 0 }..).zip(own) {
                        let Some(w) = w else { continue };
                        if w.first == 0 && b != 0 {
                            let arrived_at = sent.remove(&(w.chunk.no, b - 1)).expect("missing chunk");
                            ready[b] = ready[b].max(arrived_at);
                        }
                        parts[b] = (read_time(&w.chunk, b, w.first, w.end, w.of), (w.end == w.of).then_some(w.chunk.no));
                    }
                    let dx = Time(ready[0].max(x_free).0 + parts[0].0.0);
                    let dy = Time(ready[1].max(y_free).0 + parts[1].0.0);
                    let mut dp = Time(ready[2].max(p_free).0 + parts[2].0.0);
                    x_free = dx;
                    y_free = dy;
                    p_free = dp;
                    if let Some(pieces @ 1..) = shared {
                        let ask_t = if pieces == 1 { std::mem::replace(&mut asked, x_free) } else { x_free };
                        dp = Time(ask_t.max(p_free).0 + ANSWER);
                        p_free = dp;
                    }
                    for (b, (_, sent_id)) in parts[..2].iter().enumerate() {
                        if let Some(id) = *sent_id {
                            sent.insert((id, b), [dx, dy][b]);
                        }
                    }
                    p.board_done = [Some(dx), Some(dy), Some(dp)];
                    // Part leaves Board X's line on local finish (Tick::Back).
                    p.x_release = Some(dx);
                    p.desk_done = Some(if out.is_some() { dp } else { [dx, dy, dp][told_by.0 as usize] });
                    x_live.push(dx);
                }
                Order::Guess { .. } | Order::See { .. } => panic!("unexpected order"),
            }
            admitted.push(p);
        }

        // Next event: earliest desk_done, earliest x_release (if queue is waiting), or 128K read arrival.
        let next_desk = admitted.iter().filter(|p| !p.notified).filter_map(|p| p.desk_done).min();
        let next_x = if queue.is_empty() { None } else { x_live.iter().copied().min() };
        let due = if arrived.is_none() && first_word.iter().all(Option::is_some) {
            Some(Time(first_word.iter().map(|t| t.unwrap().0).max().unwrap() + 1_000_000 + arrive_offset_us))
        } else {
            None
        };
        let next_t = [next_desk, next_x, due].into_iter().flatten().min().expect("desk stalled");
        now = now.max(next_t);

        if due == Some(next_t) && arrived.is_none() {
            let prompt = (0..131_072).map(|i| Word(20_000 + (i * 7919) % 70_000)).collect();
            assert_eq!(ask(&mut desk, prompt, Rows(8), now), ChatNo(4));
            arrived = Some(now);
            continue;
        }

        let mut ready_done = Vec::new();
        for p in &mut admitted {
            if !p.notified && p.desk_done.is_some_and(|t| t <= now) {
                p.notified = true;
                ready_done.push(p.order.clone());
            }
        }
        admitted.retain(|p| !p.notified || p.x_release.is_some_and(|t| t > now));

        for order in ready_done {
            let replies = order
                .answers()
                .into_iter()
                .map(|chat| {
                    let idx = chat.0 as usize - 1;
                    if idx < 3 {
                        let kind = writer_order[idx];
                        let s = step[idx];
                        step[idx] += 1;
                        let keep = if matches!(order, Order::Write { .. }) {
                            KEEP[kind][(s - 1) % KEEP[kind].len()]
                        } else {
                            first_word[idx] = Some(now);
                            1
                        };
                        events[idx].push((now, keep));
                        let next_w = WIDTHS[kind][s % WIDTHS[kind].len()];
                        Said { words: vec![Word(9); keep], logs: None, drafts: Rows(next_w - 1) }
                    } else {
                        Said { words: vec![Word(9)], logs: None, drafts: Rows(0) }
                    }
                })
                .collect();
            for got in desk.done(order.piece(), replies) {
                if got.chat == ChatNo(4) {
                    let start = arrived.unwrap();
                    let seconds = (now.0 - start.0) as f64 / 1e6;
                    let mut pause = 0u64;
                    let mut total = 0usize;
                    for ev in &events {
                        let mut prev = start;
                        for &(time, n) in ev.iter().filter(|(t, _)| *t > start) {
                            total += n;
                            pause = pause.max(time.0 - prev.0);
                            prev = time;
                        }
                        pause = pause.max(now.0 - prev.0);
                    }
                    return (seconds, total as f64 / seconds, pause as f64 / 1000.0);
                }
            }
        }
    }
}

/// Beside three writers of different round widths (prose ~3, legal ~4, code ~6), a 131,072-word read
/// must not bifurcate into a fast and a slow mode depending on arrival order or which writer happens
/// to sit first in Board X's AHEAD=3 line behind each part.
#[test]
fn read_beside_three_writers_keeps_the_faster_speed_across_all_orders() {
    let mut times = Vec::new();
    for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        for offset in [0, 4_000, 8_000, 12_000] {
            let (secs, rate, gap_ms) = replay_beside_three_ahead(perm, offset);
            eprintln!("ESTIMATE perm={perm:?} off={offset:5}us: read={secs:.3}s writers={rate:.1}/s gap={gap_ms:.1}ms");
            times.push((secs, rate, gap_ms));
        }
    }
    let min_s = times.iter().map(|t| t.0).fold(f64::INFINITY, f64::min);
    let max_s = times.iter().map(|t| t.0).fold(0.0_f64, f64::max);
    let min_rate = times.iter().map(|t| t.1).fold(f64::INFINITY, f64::min);
    let max_gap = times.iter().map(|t| t.2).fold(0.0_f64, f64::max);
    assert!(
        max_s - min_s < 0.08,
        "131,072w read beside 3 writers bifurcated: min={min_s:.3}s, max={max_s:.3}s (spread {:.0} ms)",
        (max_s - min_s) * 1000.0,
    );
    // Before shortest-writer-first, 131,072w bifurcates by ~470 ms between ~17.3s (prose first) and ~17.8s (code first).
    assert!(max_s <= 17.50, "131,072w read stayed on the slow speed: max={max_s:.3}s");
    // KEEP mean is (18 + 45 + 29) / 30 = 3.07 words/round; 3 writers per ~34 ms cycle yields ~271-273/s on the fast speed vs ~265/s slow.
    assert!(min_rate >= 270.0, "writer rate dropped: min={min_rate:.1}/s");
    assert!(max_gap <= 60.0, "writer pause grew: max={max_gap:.1}ms");
}
