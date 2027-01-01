// SPDX-License-Identifier: Apache-2.0
//! X runs the head of a group while P finishes its predecessor. The
//! stages march together until the prompt's end. On departure the desk
//! drains both, even if no new head follows the last one.
use super::*;

// During the last return X has twenty layers to P's eleven. Two
// consecutive phases can share a letter outside the ids and Engram
// layers. Leave their lookaheads (products 0 and 13) alone as well.
// In the closest case (6 pieces before 5), P hands back window 19
// in part 11 * 7 = 77, X next needs it in part 13 * 6 = 78.
const BOUNDARIES: [usize; 15] = [0, 1, 2, 3, 5, 7, 9, 11, 13, 14, 15, 17, 18, 19, 20];

impl Cuts {
    pub(crate) fn ending_parts(self) -> u8 {
        assert!(self.ends && (5..=9).contains(&self.count()));
        ((BOUNDARIES.len() - 1) * (self.count() + 1)) as u8
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Head {
    group: Group,
    phase: Phase,
    next: Option<Phase>,
}

impl Head {
    fn new(m: &Memory, w: &Work) -> Option<Self> {
        let group = Group::new(m, &w.chunk);
        let stride = group.cuts.count() + 1;
        let part = w.first as usize;
        if w.of == PARTS {
            assert!(!group.cuts.ends);
            return (part < PARTNER.start * stride).then(|| Self { group, phase: group.phase(w), next: None });
        }
        assert_eq!(w.of, group.cuts.ending_parts());
        let slot = part / stride;
        let layer = BOUNDARIES[slot];
        let width = BOUNDARIES[slot + 1] - layer;
        let at = layer * stride + (part % stride) * width;
        Some(Self { group, phase: group.phase_at(at), next: (width == 2).then(|| group.phase_at(at + 1)) })
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Finish {
    pub group: Group,
    pub from: u32,
    pub opening: bool,
    part: u8,
    of: u8,
    restore: bool,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum Split {
    First { hand: Option<Finish>, work: Option<Head> },
    Start { part: u8 },
    Last(Finish),
}

impl Finish {
    fn phase(self) -> Option<Phase> {
        let count = self.group.cuts.count();
        let n = self.part.checked_sub(1)? as usize;
        let layer = PARTNER.start + n / (count + 1);
        let index = n % (count + 1);
        (layer < PARTNER.end).then_some(if index < count {
            Phase::Attention { layer, index }
        } else {
            Phase::Experts { layer }
        })
    }

    fn on_last(self, m: &Memory, traffic: Traffic, out: &mut Vec<Step>) {
        let g = self.group;
        if self.part == 0 {
            self.handoff(m, out);
        } else if let Some(phase) = self.phase() {
            g.work(m, phase, PARTNER, traffic, out);
            if let Phase::Experts { layer } = phase {
                if self.restore {
                    out.push(m.caches[&(layer + 20)].give_back(status(m)));
                }
                self.return_layer(m, layer, out);
            }
        } else if self.part + 1 == self.of {
            let cache = m.slots[g.slot].cache[&20];
            g.keys(m, |pass, hidden, out| pass.leave_keys(hidden, cache, out), out);
        }
    }
}

fn status(m: &Memory) -> Spot {
    m.boxes[m.rank.index() % 4].part(0, 4)
}

impl Split {
    pub(super) fn new(m: &Memory, paired: Paired<'_>) -> Self {
        assert_eq!(m.rank.count(), 8);
        let Paired { first, last } = paired;
        for w in [first, last].into_iter().flatten() {
            assert!(Group::is(&w.chunk) && w.end == w.first + 1);
        }
        let hand = last.map(|w| {
            let group = Group::new(m, &w.chunk);
            assert!(!group.cuts.ends);
            assert!(w.of as usize >= 2 + PARTNER.len() * (group.cuts.count() + 1));
            if let Some(x) = first {
                assert_eq!((x.first, x.of, x.chunk.chat), (w.first, w.of, w.chunk.chat));
                assert_eq!(x.chunk.from, w.chunk.from.plus(w.chunk.rows));
            }
            Finish {
                group,
                from: w.chunk.from.0,
                opening: w.chunk.start.is_some(),
                part: w.first,
                of: w.of,
                restore: paired.restores(),
            }
        });
        if m.stage == Stage::Last {
            return match hand {
                Some(done) => Self::Last(done),
                None => Self::Start { part: first.unwrap().first },
            };
        }
        assert_eq!(m.stage, Stage::First);
        let work = first.and_then(|w| Head::new(m, w));
        Self::First { hand, work }
    }

    pub(super) fn is_idle(self) -> bool {
        matches!(self, Self::Last(done) if done.part > 0 && done.phase().is_none() && done.part + 1 < done.of)
    }

    pub(super) fn current(self) -> Option<(Group, Phase, usize)> {
        match self {
            Self::First { work: Some(head), .. } => Some((head.group, head.phase, 0)),
            Self::Last(done) => Some((done.group, done.phase()?, 1)),
            _ => None,
        }
    }

    pub(super) fn letter(self, share: &Share, work: &[Option<Work>], piece: u64, letter: &mut Letter) {
        let m = &share.m;
        if let Self::Last(done) | Self::First { hand: Some(done), .. } = self {
            let p = &work[1].as_ref().unwrap().chunk;
            let g = done.group;
            g.headers(p, piece, g.sent(), g.space(m).sending, letter);
            if done.part == 0 && m.stage == Stage::Last {
                g.resume(m, p, letter);
            }
        }
        if let Some((g, phase, board)) = self.current() {
            let p = &work[board].as_ref().unwrap().chunk;
            g.headers(p, piece, (0..g.cuts.count()).map(|k| g.cuts.piece(k)), g.space(m).meta, letter);
            g.attention_letter(share, p, phase, letter);
        }
    }

    pub(super) fn steps(self, m: &Memory, traffic: Traffic, out: &mut Vec<Step>) {
        match self {
            Self::First { hand, work } => {
                if let Some(done) = hand {
                    if done.part == 0 {
                        done.handoff(m, out);
                    } else if let Some(Phase::Experts { layer }) = done.phase() {
                        done.return_layer(m, layer, out);
                    }
                }
                if let Some(head) = work {
                    let range = if head.group.cuts.ends { 0..20 } else { 0..PARTNER.start };
                    head.group.work(m, head.phase, range.clone(), traffic, out);
                    if let Some(phase) = head.next {
                        head.group.work(m, phase, range, traffic, out);
                    }
                }
            }
            Self::Start { part } => {
                // Queue the whole loan at once. The first handoff waits
                // for the last fill, so X can run all nine layers.
                if part == 0 {
                    for layer in PARTNER {
                        out.push(m.caches[&layer].lend(status(m)));
                    }
                }
            }
            Self::Last(done) => done.on_last(m, traffic, out),
        }
    }
}
