// SPDX-License-Identifier: Apache-2.0
use super::*;
use card::peers;

// Three six-token spans of one chat, after the first nine
// tokens. No proposals. CRCs by polynomial division with 0x82f63b78.
const QUOTE: [([u32; 14], u32); 3] = [
    ([4, 0, 6, 3669, 4104, 14, 305, 660, 273, !0, !0, !0, !0, !0], 0x1982_bf48),
    ([5, 0, 6, 14983, 109939, 515, 270, 1353, 31269, !0, !0, !0, !0, !0], 0x5896_ef01),
    ([6, 0, 6, 995, 1687, 554, 1747, 1559, 509, !0, !0, !0, !0, !0], 0x04a9_75b6),
];

fn packet(n: usize, state: u32) -> Mail {
    let (words, crc) = QUOTE[n];
    let mut bytes = [0; 60];
    bytes[..4].copy_from_slice(&crc.to_le_bytes());
    bytes[4..].copy_from_slice(words.map(u32::to_le_bytes).as_flattened());
    Mail { state: AtomicU32::new(state), body: UnsafeCell::new(bytes) }
}

fn order(mail: &Mail, tick: u64) -> State<'_> {
    let inbox = Inbox { kind: BoxKind::Single(mail), rank: 5, peer: 9, crc: Crc32c::new().unwrap() };
    State::OnCard(Tick::Write(tick, inbox))
}

fn failure(mail: &Mail, piece: u64) -> String {
    let mut state = order(mail, 3);
    state.observe(3, 0, || Ok(())).unwrap();
    let fault = state.ready(PieceNo(piece), |_| panic!("bad report delivered")).unwrap_err().to_string();
    assert!(fault.contains("card 5 and card 9"), "{fault}");
    fault
}

#[test]
fn a_missing_receipt_is_timed_from_the_local_tick() {
    let mail = packet(0, 0);
    let mut state = order(&mail, 3);
    state.observe(2, 400, || panic!("read ahead of main")).unwrap();
    assert!(!state.ready(PieceNo(4), |_| panic!()).unwrap());
    state.observe(3, 0, || Ok(())).unwrap();
    assert!(!state.ready(PieceNo(4), |_| panic!()).unwrap());
    away(&mut state);
    state.observe(4, 1, || panic!("restarted the clock")).unwrap();
    let fault = state.ready(PieceNo(4), |_| panic!()).unwrap_err().to_string();
    assert!(fault.contains("card 5 and card 9") && fault.contains("4999 ms"), "{fault}");
    assert_eq!(mail.state.load(Ordering::Acquire), 0);
}

/// The thread looks, the box is empty, and it goes to put a long pass in line. The receipt comes a moment later, the thread after the limit.
#[test]
fn a_receipt_that_came_while_the_thread_was_away_counts() {
    let mail = packet(0, 0);
    let mut state = order(&mail, 3);
    state.observe(3, 0, || Ok(())).unwrap();
    assert!(!state.ready(PieceNo(4), |_| panic!()).unwrap());
    mail.state.store(1, Ordering::Release);
    away(&mut state);
    let mut out = [0; 56];
    assert!(state.ready(PieceNo(4), |bytes| out.copy_from_slice(bytes)).unwrap());
    assert_eq!(&out, QUOTE[0].0.map(u32::to_le_bytes).as_flattened());
    assert_eq!(mail.state.load(Ordering::Acquire), 0);
}

/// The third round is in the first one's mailbox, also where a pass stands between the two.
#[test]
fn two_reports_share_a_mailbox_until_the_first_is_taken() {
    let mails = [packet(0, READY), packet(1, READY)];
    let shared = |line: &[State]| doubled(line.iter().filter_map(State::mailbox));
    for between in [order(&mails[1], 4), State::OnCard(Tick::Back(4))] {
        let mut line = [order(&mails[0], 3), between, order(&mails[0], 5)];
        assert!(shared(&line));
        line[0].observe(3, 0, || Ok(())).unwrap();
        assert!(shared(&line), "the card is through with the first round, and its report still lies there");
        mails[0].state.store(READY, Ordering::Release);
        assert!(line[0].ready(PieceNo(4), |_| ()).unwrap());
        assert!(!shared(&line));
    }
}

/// For as long as a receipt may take.
fn away(state: &mut State) {
    let State::Waiting { since, .. } = state else { panic!("no clock runs") };
    *since -= Duration::from_millis(4_999);
}

#[test]
fn local_status_wins_even_when_the_sender_never_published() {
    let mail = packet(0, 0);
    let mut state = order(&mail, 3);
    let mut status = [0; 16];
    status[..4].copy_from_slice(&258u32.to_le_bytes());
    status[4] = 1;
    let fault = state.observe(3, 0, || peers::check(5, &status)).unwrap_err();
    assert_eq!(fault.to_string(), "card 5 and card 1: rail CRC32C mismatch");
}

#[test]
fn broken_mail_and_wrong_piece_and_checksum_are_distinct() {
    assert!(failure(&packet(0, 2), 4).contains("broken"));
    let wrong = packet(0, 1);
    assert!(failure(&wrong, (1 << 32) + 4).contains("wrong receipt piece"));
    assert_eq!(wrong.state.load(Ordering::Acquire), 2);
    let mut damage = packet(0, 1);
    damage.body.get_mut()[59] ^= 1;
    assert!(failure(&damage, 4).contains("CRC32C mismatch"));
    assert_eq!(damage.state.load(Ordering::Acquire), 2);
}

#[test]
fn three_rounds_of_one_quote_share_two_parities() {
    let even = packet(0, 0);
    let odd = packet(1, 1);
    let mut line = [order(&even, 7), order(&odd, 8), order(&even, 9)];
    for state in &mut line {
        state.observe(9, 0, || Ok(())).unwrap();
    }
    assert!(!line[0].ready(PieceNo(4), |_| panic!()).unwrap());
    assert_eq!(odd.state.load(Ordering::Acquire), 1);
    even.state.store(1, Ordering::Release);
    for (n, state) in line.iter_mut().enumerate() {
        let rail = [&even, &odd][n % 2];
        let mut out = [0; 56];
        assert!(state.ready(PieceNo(4 + n as u64), |bytes| {
            assert_eq!(rail.state.load(Ordering::Acquire), 1);
            out.copy_from_slice(bytes);
        }).unwrap());
        assert_eq!(&out, QUOTE[n].0.map(u32::to_le_bytes).as_flattened());
        assert!(matches!(state, State::Answered));
        assert_eq!(rail.state.load(Ordering::Acquire), 0);
        if n == 0 {
            // SAFETY: the first consumer released this parity above.
            unsafe { *even.body.get() = packet(2, 0).body.into_inner() };
            even.state.store(1, Ordering::Release);
        }
    }
}

/// A server that has been at work for days: the card counts in 32 bits.
#[test]
fn what_stands_behind_the_last_word_of_the_count_is_not_answered_yet() {
    let (last, next) = (u64::from(u32::MAX), 1 << 32);
    let mail = packet(0, 0);
    for mut state in [State::OnCard(Tick::Main(next)), State::OnCard(Tick::Back(next)), order(&mail, next)] {
        state.observe(last, last, || panic!("looked before the round was through")).unwrap();
        assert!(matches!(state, State::OnCard(_)));
        state.observe(next, next, || Ok(())).unwrap();
        assert!(!matches!(state, State::OnCard(_)));
    }
}

#[test]
fn wrapped_u32_tick_is_not_already_complete() {
    let last = u64::from(u32::MAX);
    let next = last + 1;
    let mut main = State::OnCard(Tick::Main(next));
    main.observe(last, 0, || Ok(())).unwrap();
    assert!(!main.ready(PieceNo(1), |_| {}).unwrap(), "tick past u32::MAX was treated as already done");

    let mail = packet(0, 0);
    let mut write = order(&mail, next);
    write.observe(last, 0, || panic!("checked card status before tick past u32::MAX finished")).unwrap();
    assert!(matches!(write, State::OnCard(_)), "write tick past u32::MAX left OnCard prematurely");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Main,
    Write,
    Back,
}

struct Entry<'a> {
    id: usize,
    kind: Kind,
    tick: u64,
    state: State<'a>,
    left: bool,
}

fn step_line(line: &mut [Entry<'_>], main: u64, back: u64, ended: &mut Vec<usize>) {
    walk(
        line.iter_mut(),
        main,
        back,
        |one, main, back| one.state.observe(main, back, || Ok(())),
        |one| matches!(one.state, State::OnCard(_)),
        |one| &mut one.left,
        |one| {
            let through = match one.kind {
                Kind::Main | Kind::Write => one.tick <= main,
                Kind::Back => one.tick <= back,
            };
            assert!(through, "entry {} ({:?}, tick {}) reported before through at (main={main}, back={back})", one.id, one.kind, one.tick);
            ended.push(one.id);
            Ok(())
        },
    )
    .unwrap();
}

fn build_line<'a>(kinds: &[Kind], mails: &'a [Mail]) -> (Vec<Entry<'a>>, u64, u64) {
    let (mut main_t, mut back_t) = (0u64, 0u64);
    let entries = kinds
        .iter()
        .enumerate()
        .map(|(id, &kind)| {
            let (tick, state) = match kind {
                Kind::Main => {
                    main_t += 1;
                    (main_t, State::OnCard(Tick::Main(main_t)))
                }
                Kind::Write => {
                    main_t += 1;
                    (main_t, order(&mails[id], main_t))
                }
                Kind::Back => {
                    back_t += 1;
                    (back_t, State::OnCard(Tick::Back(back_t)))
                }
            };
            Entry { id, kind, tick, state, left: false }
        })
        .collect();
    (entries, main_t, back_t)
}

#[test]
fn main_old_and_back_new_keeps_line_sequence() {
    let mails = [packet(0, 0), packet(1, 0)];
    let (mut line, _, _) = build_line(&[Kind::Write, Kind::Back], &mails);
    let mut ended = vec![];
    // Preemption between reading main (old: 0) and back (new: 1): 5810 is through, 5809 is not yet seen.
    step_line(&mut line, 0, 1, &mut ended);
    assert_eq!(ended, [], "later Back order must wait for earlier Write order");
    assert!(matches!(line[0].state, State::OnCard(_)));
    assert!(matches!(line[1].state, State::Answered));

    step_line(&mut line, 1, 1, &mut ended);
    assert_eq!(ended, [0, 1], "orders must be reported once in line sequence");
    assert!(matches!(line[0].state, State::Waiting { .. }));

    step_line(&mut line, 2, 2, &mut ended);
    assert_eq!(ended, [0, 1], "no order may be reported twice");
}

#[test]
fn back_late_and_main_new_keeps_line_sequence_and_starts_write_clock() {
    let mails = [packet(0, 0), packet(1, 0)];
    let (mut line, _, _) = build_line(&[Kind::Back, Kind::Write], &mails);
    let mut ended = vec![];
    // Back copy still on its way while main finished the Write behind it.
    step_line(&mut line, 1, 0, &mut ended);
    assert_eq!(ended, [], "later Write order must wait for earlier Back order");
    assert!(matches!(line[0].state, State::OnCard(_)));
    let State::Waiting { since, .. } = line[1].state else {
        panic!("observe must still start the receipt clock for the completed Write behind Back");
    };

    step_line(&mut line, 1, 1, &mut ended);
    assert_eq!(ended, [0, 1], "orders must be reported once in line sequence");
    let State::Waiting { since: after, .. } = line[1].state else {
        panic!("Write must remain Waiting");
    };
    assert_eq!(since, after, "receipt clock must not restart");
}

fn monotonic_paths(max_m: u64, max_b: u64) -> Vec<Vec<(u64, u64)>> {
    let mut out = vec![];
    fn dfs(m: u64, b: u64, max_m: u64, max_b: u64, cur: &mut Vec<(u64, u64)>, out: &mut Vec<Vec<(u64, u64)>>) {
        if m == max_m && b == max_b {
            out.push(cur.clone());
            return;
        }
        if m < max_m {
            cur.push((m + 1, b));
            dfs(m + 1, b, max_m, max_b, cur, out);
            cur.pop();
        }
        if b < max_b {
            cur.push((m, b + 1));
            dfs(m, b + 1, max_m, max_b, cur, out);
            cur.pop();
        }
    }
    dfs(0, 0, max_m, max_b, &mut vec![(0, 0)], &mut out);
    // Also test coarse jumps (all-back-first, all-main-first, and all-at-once).
    out.push(vec![(0, max_b), (max_m, max_b)]);
    out.push(vec![(max_m, 0), (max_m, max_b)]);
    out.push(vec![(max_m, max_b)]);
    out
}

#[test]
fn every_mix_of_main_write_and_back_in_lines_of_one_to_four() {
    let all_kinds = [Kind::Main, Kind::Write, Kind::Back];
    let mails = [packet(0, 0), packet(1, 0), packet(2, 0), packet(0, 0)];
    let mut tested_mixes = 0usize;
    for len in 1..=4usize {
        let total = 3usize.pow(len as u32);
        for code in 0..total {
            tested_mixes += 1;
            let mut x = code;
            let kinds: Vec<Kind> = (0..len)
                .map(|_| {
                    let k = all_kinds[x % 3];
                    x /= 3;
                    k
                })
                .collect();
            let (_, max_m, max_b) = build_line(&kinds, &mails);
            for path in monotonic_paths(max_m, max_b) {
                let (mut line, _, _) = build_line(&kinds, &mails);
                let mut ended = vec![];
                for &(m, b) in &path {
                    step_line(&mut line, m, b, &mut ended);
                    // Sequence must always be an exact prefix 0..ended.len().
                    let expected: Vec<usize> = (0..ended.len()).collect();
                    assert_eq!(ended, expected, "kinds={kinds:?}, path={path:?}, at ({m}, {b})");
                    // Every Write whose main tick has passed must already have started its receipt clock.
                    for e in &line {
                        if e.kind == Kind::Write && e.tick <= m {
                            assert!(matches!(e.state, State::Waiting { .. }), "kinds={kinds:?}: Write {} missed observe at ({m}, {b})", e.id);
                        }
                    }
                    // No entry after the first still-OnCard entry may have left.
                    if let Some(first_on_card) = line.iter().position(|e| matches!(e.state, State::OnCard(_))) {
                        assert!(ended.len() <= first_on_card, "kinds={kinds:?}: left past OnCard {first_on_card} at ({m}, {b})");
                    }
                }
                let expected: Vec<usize> = (0..len).collect();
                assert_eq!(ended, expected, "kinds={kinds:?}, path={path:?}: missing ends");
                // Extra poll at final ticks must not double-report.
                step_line(&mut line, max_m, max_b, &mut ended);
                assert_eq!(ended, expected, "kinds={kinds:?}: duplicate end on extra poll");
            }
        }
    }
    assert_eq!(tested_mixes, 3 + 9 + 27 + 81);
}

#[test]
fn multi_chat_receipt_mailbox_accepts_and_checks_all_chats() {
    let crc = Crc32c::new().unwrap();
    for chats in 2..=4usize {
        let piece = 0x0000_0003_0000_002a_u64;
        let lo = piece as u32;
        let hi = (piece >> 32) as u32;
        let mut body = [0u8; MAX_REPORT];
        for c in 0..chats {
            let mut words = [0u32; 14];
            words[0] = lo;
            words[1] = hi;
            words[2] = 1 + (c as u32 % 3);
            words[3] = 100 + c as u32;
            words[4..14].fill(!0);
            body[c * REPORT..(c + 1) * REPORT].copy_from_slice(words.map(u32::to_le_bytes).as_flattened());
        }
        let mut metas = Vec::with_capacity(chats * 32);
        for c in 0..chats {
            let meta = [1u32, 100 + 71 * c as u32, 0x1020_3040 + c as u32, 0x5060_7080, lo, hi, c as u32, 2];
            metas.extend_from_slice(meta.map(u32::to_le_bytes).as_flattened());
        }
        let metas_crc = crc.checksum(&metas);
        let sum = crc.checksum(&body[..chats * REPORT]);
        let mail = MultiMail {
            state: AtomicU32::new(READY),
            crc: UnsafeCell::new(sum),
            chats: UnsafeCell::new(chats as u32),
            metas_crc: UnsafeCell::new(metas_crc),
            body: UnsafeCell::new(body),
            _tail: [0u8; 16],
        };
        let inbox = Inbox { kind: BoxKind::Multi(&mail, chats, metas_crc), rank: 0, peer: 8, crc };
        let mut state = State::OnCard(Tick::Write(1, inbox));
        state.observe(1, 0, || Ok(())).unwrap();
        let mut got = Vec::new();
        assert!(state.ready(PieceNo(piece), |b| got.extend_from_slice(b)).unwrap());
        assert_eq!(got, &body[..chats * REPORT]);
        assert_eq!(mail.state.load(Ordering::Acquire), EMPTY);

        // Swapping two chats' metas (keeping chat 0 identical when chats >= 3) must fail and mark mailbox Broken.
        let mut swapped = metas.clone();
        let (a, b) = if chats >= 3 { (1, 2) } else { (0, 1) };
        let (head, tail) = swapped.split_at_mut(b * 32);
        head[a * 32..(a + 1) * 32].swap_with_slice(&mut tail[..32]);
        let swapped_crc = crc.checksum(&swapped);
        assert_ne!(swapped_crc, metas_crc);
        let swap_mail = MultiMail {
            state: AtomicU32::new(READY),
            crc: UnsafeCell::new(sum),
            chats: UnsafeCell::new(chats as u32),
            metas_crc: UnsafeCell::new(swapped_crc),
            body: UnsafeCell::new(body),
            _tail: [0u8; 16],
        };
        let swap_inbox = Inbox { kind: BoxKind::Multi(&swap_mail, chats, metas_crc), rank: 0, peer: 8, crc };
        let mut swap_state = State::OnCard(Tick::Write(1, swap_inbox));
        swap_state.observe(1, 0, || Ok(())).unwrap();
        let err = swap_state.ready(PieceNo(piece), |_| panic!("swapped-chat receipt delivered")).unwrap_err().to_string();
        assert!(err.contains("wrong receipt chat metas"), "{err}");
        assert_eq!(swap_mail.state.load(Ordering::Acquire), BROKEN);

        // Corrupted piece in chat 1 must fail and mark mailbox Broken.
        let mut bad_body = body;
        bad_body[REPORT] ^= 1;
        let bad_sum = crc.checksum(&bad_body[..chats * REPORT]);
        let bad_mail = MultiMail {
            state: AtomicU32::new(READY),
            crc: UnsafeCell::new(bad_sum),
            chats: UnsafeCell::new(chats as u32),
            metas_crc: UnsafeCell::new(metas_crc),
            body: UnsafeCell::new(bad_body),
            _tail: [0u8; 16],
        };
        let bad_inbox = Inbox { kind: BoxKind::Multi(&bad_mail, chats, metas_crc), rank: 0, peer: 8, crc };
        let mut bad_state = State::OnCard(Tick::Write(1, bad_inbox));
        bad_state.observe(1, 0, || Ok(())).unwrap();
        let err = bad_state.ready(PieceNo(piece), |_| panic!("corrupted piece delivered")).unwrap_err().to_string();
        assert!(err.contains("wrong receipt piece"), "{err}");
        assert_eq!(bad_mail.state.load(Ordering::Acquire), BROKEN);
    }
}
