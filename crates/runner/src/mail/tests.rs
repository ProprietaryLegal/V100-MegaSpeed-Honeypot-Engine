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

fn order(mail: &Mail, tick: u32) -> State<'_> {
    let inbox = Inbox { mail, rank: 5, peer: 9, crc: Crc32c::new().unwrap() };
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

#[test]
#[ignore = "finding 2"]
fn wrapped_u32_tick_is_not_already_complete() {
    let next = u32::MAX.wrapping_add(1);
    let mut main = State::OnCard(Tick::Main(next));
    main.observe(u32::MAX, 0, || Ok(())).unwrap();
    assert!(!main.ready(PieceNo(1), |_| {}).unwrap(), "tick wrapped past u32::MAX was treated as already done");

    let mail = packet(0, 0);
    let mut write = order(&mail, next);
    write.observe(u32::MAX, 0, || panic!("checked card status before wrapped tick finished")).unwrap();
    assert!(matches!(write, State::OnCard(_)), "wrapped write tick left OnCard prematurely");
}
