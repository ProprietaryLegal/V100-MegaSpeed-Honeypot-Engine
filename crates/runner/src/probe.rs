// SPDX-License-Identifier: Apache-2.0
//! Idle liveness probe for [`crate::Errand::Probe`].
//!
//! Instead of replaying a model's recorded blank round (which can write into slot 0's caches,
//! rings, state tracks, drafter rings or expert directories), every card reserves a 1 KiB tail
//! at the end of its mapped block, past the model plan and staged rail buffers. Multi-card
//! groups run one 16-byte `links_sum` across their board and verify that `fault == 0` and the
//! box generation advanced; a single card round-trips a monotonic 64-bit tag through its tail
//! with `round_letter`.

use card::{Done, Fault, Place, Queue, peers};
use doors::{Ground, Kernels, On, Spot, links};
use model::{Part, Step};
use units::CardNo;

/// Dedicated tail at the end of each card's mapped block, strictly behind `Part` and `Rails`
/// and strictly ahead of `Joined` walk lists.
pub(crate) const TAIL: u64 = 1024;

/// Host reply bytes reserved on each desk for a probe (`[fault, reserved, generation]` or tag).
pub(crate) const REPLY: u64 = 16;

/// Device steps and letter writes that one idle probe puts on a card's queue.
pub struct Sent {
    pub steps: Vec<Step>,
    pub parts: Vec<(Spot, usize)>,
    pub copies: Vec<(Spot, Spot)>,
    pub letter: Vec<u8>,
}

/// Mapped block size for `part` on `rank` of `cards`, including the probe tail.
pub fn block_bytes<P: Part>(part: &P, rank: usize, cards: usize) -> Done<u64> {
    let here = if cards > 4 { crate::rails::extent(part, rank, cards)? } else { part.plan().here };
    here.checked_add(TAIL)
        .and_then(|n| n.checked_next_multiple_of(card::Sort::Card.page()))
        .ok_or_else(|| Fault::refused("model exceeds the card's address space"))
}

enum Kind {
    /// Single card: H2D and D2H of a monotonic 64-bit tag through dedicated device scratch.
    Alone { scratch: Spot },
    /// Multi-card board (2 or 4 cards): one 16-byte `links_sum` across the board and its 16-byte box header.
    Board { step: Step, status: Spot },
}

/// Per-card idle probe plan and monotonic completion counter.
pub(crate) struct Probe {
    kind: Kind,
    count: u64,
}

impl Probe {
    /// Builds the probe for `me` inside its mapped block of `block_bytes` (and peers' blocks for multi-card).
    pub(crate) fn new(me: CardNo, block_bytes: u64, peer_bytes: &[u64]) -> Done<Self> {
        if block_bytes < TAIL || !block_bytes.is_multiple_of(16) {
            return Err(Fault::refused(format!("card {}: invalid block size {block_bytes} for probe tail", me.0)));
        }
        if peer_bytes.is_empty() {
            let scratch = Spot { on: On::Here, at: block_bytes - TAIL, bytes: 8 };
            return Ok(Self { kind: Kind::Alone { scratch }, count: 0 });
        }
        let cards = peer_bytes.len();
        let rank_all = usize::from(me.0);
        if (cards != 2 && (cards < 4 || !cards.is_multiple_of(4))) || rank_all >= cards || peer_bytes[rank_all] != block_bytes {
            return Err(Fault::refused(format!("card {}: invalid peer group of {cards} for probe", me.0)));
        }
        let board = if cards == 2 { 2 } else { 4 };
        let first = rank_all / board * board;
        let rank = rank_all - first;
        const STRIDE: i32 = 16;
        let box_bytes = 256 + 2 * (board as u64 - 1) * STRIDE as u64;
        let mut boxes = Vec::with_capacity(board);
        for i in 0..board {
            let peer = first + i;
            let pbytes = peer_bytes[peer];
            if pbytes < TAIL || !pbytes.is_multiple_of(16) {
                return Err(Fault::refused(format!("card {peer}: invalid peer block size {pbytes} for probe tail")));
            }
            let on = if i == rank { On::Here } else { On::Peer(peer as u8) };
            boxes.push(Spot { on, at: pbytes - TAIL, bytes: box_bytes });
        }
        let hidden = Spot { on: On::Here, at: block_bytes - TAIL + 512, bytes: 16 };
        let sum = links::Sum {
            rank: rank as i32,
            cards: board as i32,
            stride: STRIDE,
            box0: boxes[0],
            box1: boxes[1],
            box2: (board == 4).then(|| boxes[2]),
            box3: (board == 4).then(|| boxes[3]),
            rows: 1,
            width: 8,
            hidden,
        };
        sum.check().map_err(Fault::refused)?;
        let status = boxes[rank].part(0, REPLY);
        Ok(Self { kind: Kind::Board { step: sum.into(), status }, count: 0 })
    }

    /// Queues one probe on `queue` using `letter` and `answer` of a free desk, returning `(tick, expected)`.
    pub(crate) fn queue<'id>(
        &mut self,
        queue: &Queue<'id>,
        kernels: &Kernels,
        ground: &Ground<'id>,
        letter: Place<'id>,
        answer: Place<'id>,
    ) -> Done<(u32, u64)> {
        let expected = self.count.checked_add(1).ok_or_else(|| Fault::refused("probe counter overflow"))?;
        match &self.kind {
            Kind::Alone { scratch } => {
                let from = letter.part(0, 8).ok_or_else(|| Fault::refused("short probe letter"))?;
                let to = answer.part(0, 8).ok_or_else(|| Fault::refused("short probe answer"))?;
                // SAFETY: this desk is not in line on the card, so only the host touches its letter now.
                unsafe { from.on_host() }.expect("a letter lies on the host").copy_from_slice(&expected.to_le_bytes());
                // SAFETY: this desk is not in line on the card, so clearing its answer pocket avoids stale reads.
                unsafe { to.on_host() }.expect("an answer lies on the host").fill(0);
                let card_scratch = ground.place(*scratch)?;
                kernels.letter(queue, &[(card_scratch, from)])?;
                kernels.letter(queue, &[(to, card_scratch)])?;
            }
            Kind::Board { step, status } => {
                let to = answer.part(0, REPLY).ok_or_else(|| Fault::refused("short probe answer"))?;
                // SAFETY: this desk is not in line on the card, so clearing its status pocket avoids stale reads.
                unsafe { to.on_host() }.expect("an answer lies on the host").fill(0);
                crate::graphs::put(kernels, ground, queue, step)?;
                kernels.letter(queue, &[(to, ground.place(*status)?)])?;
            }
        }
        let tick = queue.tick()?;
        self.count = expected;
        Ok((tick, expected))
    }

    /// Verifies the completed host reply once the probe's tick has passed.
    pub(crate) fn verify(&self, me: CardNo, expected: u64, reply: &[u8]) -> Done {
        match &self.kind {
            Kind::Alone { .. } => {
                let raw: [u8; 8] = reply.get(..8).and_then(|b| b.try_into().ok()).ok_or_else(|| Fault::refused("short probe reply"))?;
                let got = u64::from_le_bytes(raw);
                if got != expected {
                    return Err(Fault::refused(format!("card {}: probe reply {got}, expected {expected}", me.0)));
                }
                Ok(())
            }
            Kind::Board { .. } => {
                let header = reply.get(..REPLY as usize).ok_or_else(|| Fault::refused("short probe status"))?;
                peers::check(me.0.into(), header)?;
                let got = u64::from_le_bytes(header[8..16].try_into().unwrap());
                if got != expected {
                    return Err(Fault::refused(format!("card {}: probe generation {got}, expected {expected}", me.0)));
                }
                Ok(())
            }
        }
    }

    fn described(&self) -> Sent {
        match &self.kind {
            Kind::Alone { scratch } => Sent { steps: vec![], parts: vec![(*scratch, 0)], copies: vec![], letter: 1u64.to_le_bytes().to_vec() },
            Kind::Board { step, .. } => Sent { steps: vec![*step], parts: vec![], copies: vec![], letter: vec![] },
        }
    }
}

/// What an idle server sends to `parts[rank]` when no chat has asked anything.
pub fn sent<P: Part>(parts: &[P], rank: usize) -> Done<Sent> {
    let peer_bytes: Vec<u64> = parts
        .iter()
        .enumerate()
        .map(|(r, p)| block_bytes(p, r, parts.len()))
        .collect::<Done<_>>()?;
    let peers = if parts.len() == 1 { &[][..] } else { &peer_bytes[..] };
    Ok(Probe::new(CardNo(rank as u8), peer_bytes[rank], peers)?.described())
}

#[cfg(test)]
mod tests {
    use super::*;
    use doors::Launch;

    #[test]
    fn probe_stays_strictly_inside_tail_for_every_group_size() {
        let page = card::Sort::Card.page();
        for cards in [1usize, 2, 4, 8, 12] {
            // Give boards distinct extents (as 12-card X vs Y/P have) and check boundary rounding too.
            let extents: Vec<u64> = (0..cards).map(|r| (r as u64 / 4 + 1) * (16 << 20) - 512).collect();
            let blocks: Vec<u64> = extents.iter().map(|&h| (h + TAIL).next_multiple_of(page)).collect();
            let peer_slice = if cards == 1 { &[][..] } else { &blocks[..] };
            for rank in 0..cards {
                let probe = Probe::new(CardNo(rank as u8), blocks[rank], peer_slice).unwrap();
                let sent = probe.described();
                if cards == 1 {
                    assert!(sent.steps.is_empty());
                    assert_eq!(sent.parts.len(), 1);
                    let (spot, _) = sent.parts[0];
                    assert_eq!(spot.on, On::Here);
                    assert!(spot.at >= extents[rank] && spot.end() <= blocks[rank]);
                } else {
                    assert!(sent.parts.is_empty() && sent.copies.is_empty());
                    assert_eq!(sent.steps.len(), 1);
                    let Step::Run(Launch::LinksSum(d)) = sent.steps[0] else { panic!("expected links_sum") };
                    d.check().unwrap();
                    let board = if cards == 2 { 2 } else { 4 };
                    let first = rank / board * board;
                    for (_, _, spot) in Launch::LinksSum(d).touches() {
                        let owner = match spot.on {
                            On::Here => rank,
                            On::Peer(p) => {
                                assert!((first..first + board).contains(&(p as usize)) && p as usize != rank);
                                p as usize
                            }
                            On::Host => panic!("probe must not touch host rails"),
                        };
                        assert!(spot.at >= extents[owner] && spot.end() <= blocks[owner], "rank {rank} touched {spot:?} outside tail of rank {owner}");
                    }
                }
            }
        }
    }

    #[test]
    fn verify_checks_tag_fault_and_generation() {
        let block = 4 << 20;
        let alone = Probe::new(CardNo(0), block, &[]).unwrap();
        alone.verify(CardNo(0), 2, &2u64.to_le_bytes()).unwrap();
        assert!(alone.verify(CardNo(0), 2, &1u64.to_le_bytes()).unwrap_err().to_string().contains("probe reply 1, expected 2"));
        assert!(alone.verify(CardNo(0), 2, &[0; 4]).is_err());

        let board = Probe::new(CardNo(5), block, &[block; 8]).unwrap();
        let mut header = [0u8; 16];
        header[8..16].copy_from_slice(&3u64.to_le_bytes());
        board.verify(CardNo(5), 3, &header).unwrap();
        assert!(board.verify(CardNo(5), 4, &header).unwrap_err().to_string().contains("probe generation 3, expected 4"));
        // Peer 2 on board 1 (= global rank 6) timed out: fault = 4 + 2 = 6.
        header[..4].copy_from_slice(&6u32.to_le_bytes());
        let why = board.verify(CardNo(5), 3, &header).unwrap_err().to_string();
        assert!(why.contains("card 5 and card 6") && why.contains("timed out"), "{why}");
        assert!(board.verify(CardNo(5), 3, &[0; 12]).is_err());
    }

    #[test]
    fn probe_rejects_bad_layout_and_group_sizes() {
        let block = 4 << 20;
        assert!(Probe::new(CardNo(0), 512, &[]).is_err());
        assert!(Probe::new(CardNo(0), block + 8, &[]).is_err());
        for bad in [3usize, 5, 6] {
            assert!(Probe::new(CardNo(0), block, &vec![block; bad]).is_err());
        }
        assert!(Probe::new(CardNo(4), block, &[block; 4]).is_err());
        assert!(Probe::new(CardNo(0), block, &[block, block + (2 << 20)]).is_ok());
        assert!(Probe::new(CardNo(0), block + (2 << 20), &[block, block]).is_err());
    }
}
