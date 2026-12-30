// SPDX-License-Identifier: Apache-2.0
//! A long pass of one chat on four cards. Each card keeps a quarter of the rows from the first layer to the last: their streams, their attention, their feed-forward products. Between two mixers a card
//! makes one launch of all that is multiplied by rows (`state_nano_between`); a recurrence and the experts need the rows of all cards and have only a quarter of their weights, so what they make goes
//! straight into the memory of the card that keeps the row (`experts_nano_pass_mix`). The cards meet twice a layer.
use crate::family::{D, ReadWeights, Tape, VOCAB};
use crate::{Feed, Mixer, Shape, Share};
use doors::{experts, state};
use model::{Spot, Step};
use pack::nano::Block;
use std::collections::HashMap;

const ROW: u64 = D as u64 * 2;
/// A row's squares, before a norm: 24 parts, and the rest of a line of the card's memory.
const SIZES: u64 = 32 * 4;
/// Two blocks a processor.
const BLOCKS: i32 = 160;

/// The rows of a pass that a card keeps.
#[derive(Clone, Copy)]
pub(crate) struct Cut {
    pub rows: i32,
    pub first: i32,
    pub own: i32,
}

impl Cut {
    fn new(rank: i32, rows: i32) -> Self {
        Self { rows, first: rank * (rows / 4) + rank.min(rows % 4), own: rows / 4 + i32::from(rank < rows % 4) }
    }
    /// The card's part of a place with `bytes` for each row of the pass.
    fn of(&self, all: Spot, bytes: u64) -> Spot {
        all.part(self.first as u64 * bytes, self.own as u64 * bytes)
    }
}

/// Where the numbers of a long pass lie. Nothing of the other plans lives while it runs, so their places serve again under other names.
struct Pass<'a> {
    share: &'a Share,
    whole: &'a HashMap<u64, Spot>,
    cut: Cut,
    /// What the others know as well: the rows' next input and its squares, then who has written what.
    seen: Spot,
    sizes: Spot,
    desk: Spot,
    /// The card's own: what a product takes and leaves on the way to the next one.
    streams: Spot,
    fed: Spot,
    fed_sizes: Spot,
    shortcut: Spot,
    short_sizes: Spot,
    hidden: Spot,
}

impl Share {
    /// The launches of all layers and the last read of the streams, after its norm, in `input`. None if the rows are not one chat's, are few, or the cards have no whole matrices.
    pub(crate) fn by_rows(&self, s: &Shape) -> Option<Vec<Step>> {
        let ReadWeights::Whole(whole) = &self.read_weights else { return None };
        if s.groups != 1 || s.rows <= 64 || !self.by_rows.as_ref()?.bound() {
            return None;
        }
        let pass = Pass::new(self, whole, s.rows);
        let mut steps = vec![pass.words()];
        let mut tapes = self.tapes.iter();
        let mut attentions = 0..;
        let mut before = None;
        for block in &self.sizes.blocks {
            steps.push(pass.between(before, Some(block)));
            match block.mixer {
                Mixer::Gdp => steps.push(pass.mix(block, tapes.next())),
                Mixer::Dsa => {
                    steps.push(self.attend_rows(attentions.next()?, pass.cut, pass.cut.of(pass.seen, ROW), pass.cut.of(pass.sizes, SIZES)));
                    if block.feed == Feed::Experts {
                        steps.push(pass.mix(block, None));
                    }
                }
            }
            before = Some(block);
        }
        steps.push(pass.between(before, None));
        steps.push(pass.last());
        Some(steps)
    }

    fn on(&self, card: usize, spot: Spot) -> Spot {
        Spot { on: self.peer(card).on, ..spot }
    }
}

impl<'a> Pass<'a> {
    fn new(share: &'a Share, whole: &'a HashMap<u64, Spot>, rows: i32) -> Self {
        let cut = Cut::new(share.rank.index() as i32, rows);
        let (all, own) = (rows as u64, cut.own as u64);
        // `wide` has three rows for every row of the pass, and this card needs three for a quarter of them.
        let wide = |from: u64, rows: u64| share.wide.part(from * own * ROW, rows * own * ROW);
        let small = |from: u64, rows: u64| share.kv.part(1024 + from * SIZES, rows * SIZES);
        Self {
            share,
            whole,
            cut,
            seen: share.input.part(0, all * ROW),
            sizes: small(0, all),
            desk: share.kv.part(0, 1024),
            streams: wide(0, 3),
            fed: wide(3, 1),
            fed_sizes: small(all, own),
            shortcut: wide(4, 1),
            short_sizes: small(all + own, own),
            hidden: wide(5, 4),
        }
    }

    fn rank(&self) -> i32 {
        self.share.rank.index() as i32
    }

    fn words(&self) -> Step {
        let to = |card| self.share.on(card, self.share.mixed);
        state::NanoWords {
            rank: self.rank(),
            cards: 4,
            stride: self.share.stride,
            box0: self.share.peer(0),
            box1: self.share.peer(1),
            box2: self.share.peer(2),
            box3: self.share.peer(3),
            rows: self.cut.rows,
            entries: VOCAB / 4,
            tokens: self.share.tokens,
            shard: self.share.weights["tok_embeddings.weight"],
            mixed0: to(0),
            mixed1: to(1),
            mixed2: to(2),
            mixed3: to(3),
        }
        .into()
    }

    /// From the numbers of `before`'s mixer, or of the words, to the input of `next`'s mixer, or of the end.
    fn between(&self, before: Option<&Block>, next: Option<&Block>) -> Step {
        let share = self.share;
        let w = |name: &str, part: &str| share.weights[&format!("{name}{part}")];
        let whole = |name: &str, part: &str| self.whole[&w(name, part).at];
        let layer = |b: &Block| format!("layers.{}.", b.index);
        let mixer = before.map(layer);
        // The matrices between the mixer and the next layer, by the first part of their names, and the columns of the first.
        let feed = before.and_then(|b| match b.feed {
            Feed::None => None,
            Feed::Dense(i) => Some((format!("layers.{i}."), "ffn.ffn", 12288)),
            Feed::Experts => Some((layer(b), "shared_experts", 4096)),
        });
        let fed = |part: &str| feed.as_ref().map(|(name, _, _)| w(name, part));
        let sums = before.filter(|b| b.feed == Feed::Experts).map(layer);
        let routes = next.filter(|b| b.feed == Feed::Experts).map(layer);
        let routed = |part: &str| routes.as_ref().map(|name| w(name, part));
        let asks = next.filter(|b| b.mixer == Mixer::Gdp).map(|b| format!("{}attention.", layer(b)));
        let (next_read, next_norm) = match next.map(layer) {
            Some(name) => (w(&name, "attention_connection.reader.read_logit"), w(&name, "attention_norm.weight")),
            None => (share.weights["wide_residual_readout.read_logit"], share.weights["norm.weight"]),
        };
        let inner = feed.as_ref().map_or(0, |f| f.2);
        let every = |card, spot| Some(share.on(card, spot));
        let taken = |card, spot| routes.as_ref().map(|_| share.on(card, spot));
        state::NanoBetween {
            rank: self.rank(),
            cards: 4,
            stride: share.stride,
            box0: Some(share.peer(0)),
            box1: Some(share.peer(1)),
            box2: Some(share.peer(2)),
            box3: Some(share.peer(3)),
            rows: self.cut.rows,
            first: self.cut.first,
            own: self.cut.own,
            blocks: BLOCKS,
            heads: match before.map(|b| b.mixer) {
                None => D,
                Some(Mixer::Gdp) => 1536,
                Some(Mixer::Dsa) => 4096,
            },
            inner,
            mixed: share.mixed,
            out: mixer.as_ref().map(|name| whole(name, "attention.wo.weight")),
            write: mixer.as_ref().map(|name| w(name, "attention_connection.writer.write_logit")),
            keep: mixer.as_ref().map(|name| w(name, "attention_connection.writer.discount.retention_logit")),
            streams: before.map(|_| self.streams),
            begun: before.is_none().then_some(self.streams),
            feed_read: fed("ffn_connection.reader.read_logit"),
            feed_norm: fed("ffn_norm.weight"),
            w1: feed.as_ref().map(|(name, ffn, _)| whole(name, &format!("{ffn}.w1.weight"))),
            w2: feed.as_ref().map(|(name, ffn, _)| whole(name, &format!("{ffn}.w2.weight"))),
            feed_write: fed("ffn_connection.writer.write_logit"),
            feed_keep: fed("ffn_connection.writer.discount.retention_logit"),
            shares: sums.as_ref().map(|_| share.totals),
            shares_norm: sums.as_ref().map(|name| w(name, "routed_expert_norm.weight")),
            up: sums.as_ref().map(|name| w(name, "routed_expert_up_proj.weight")),
            next_read,
            next_norm,
            short_read: routed("shortcut_moe_reader.read_logit"),
            short_norm: routed("shortcut_moe_pre_norm.weight"),
            gate: routed("gate.weight"),
            bias: routed("router_biases"),
            down: routed("routed_expert_down_proj.weight"),
            project: asks.as_ref().map(|name| share.packed(name, "wq.weight", "w_beta.weight")),
            projected: asks.as_ref().map(|_| share.projected),
            fed: feed.as_ref().map(|_| self.fed),
            fed_sizes: feed.as_ref().map(|_| self.fed_sizes),
            hidden: feed.as_ref().map(|_| self.hidden),
            summed: sums.as_ref().map(|_| share.normed),
            shortcut: routes.as_ref().map(|_| self.shortcut),
            short_sizes: routes.as_ref().map(|_| self.short_sizes),
            logits: routes.as_ref().map(|_| share.iq),
            seen0: every(0, self.seen),
            seen1: every(1, self.seen),
            seen2: every(2, self.seen),
            seen3: every(3, self.seen),
            sizes0: every(0, self.sizes),
            sizes1: every(1, self.sizes),
            sizes2: every(2, self.sizes),
            sizes3: every(3, self.sizes),
            latent0: taken(0, share.latent),
            latent1: taken(1, share.latent),
            latent2: taken(2, share.latent),
            latent3: taken(3, share.latent),
            ids0: taken(0, share.ids),
            ids1: taken(1, share.ids),
            ids2: taken(2, share.ids),
            ids3: taken(3, share.ids),
            gains0: taken(0, share.gains),
            gains1: taken(1, share.gains),
            gains2: taken(2, share.gains),
            gains3: taken(3, share.gains),
            desk0: every(0, self.desk),
            desk1: every(1, self.desk),
            desk2: every(2, self.desk),
            desk3: every(3, self.desk),
        }
        .into()
    }

    /// The recurrence of `block`, if it has one, and its experts, if it has some.
    fn mix(&self, block: &Block, tape: Option<&Tape>) -> Step {
        let share = self.share;
        let a = format!("layers.{}.attention.", block.index);
        let w = |part: &str| tape.map(|_| share.weights[&format!("{a}{part}")]);
        let mine = |spot| tape.map(|_| spot);
        let heads = |card| tape.map(|_| share.on(card, share.mixed));
        let experts = block.feed == Feed::Experts;
        let group = |key: &str| {
            let start = |name: &str| share.weights.get(name).copied();
            experts.then(|| {
                let first = start(&format!("layers.{}.experts.0.{key}", block.index)).expect("the experts of a layer that has some");
                share.plan.weights.part(first.at, 512 * first.bytes)
            })
        };
        let routed = |spot| experts.then_some(spot);
        let sums = |card| experts.then(|| share.on(card, share.totals));
        experts::NanoPassMix {
            rank: self.rank(),
            cards: 4,
            stride: share.stride,
            box0: Some(share.peer(0)),
            box1: Some(share.peer(1)),
            box2: Some(share.peer(2)),
            box3: Some(share.peer(3)),
            rows: self.cut.rows,
            slots: share.slots.len() as i32,
            banked: mine(share.spans),
            projected: mine(share.projected),
            taps: tape.map(|_| share.packed(&a, "q_conv1d.weight", "v_conv1d.weight")),
            decay: w("decay.A_log"),
            bias: w("decay.dt_bias"),
            norm: w("o_norm.weight"),
            tail: tape.map(|t| t.tail),
            state: tape.map(|t| t.state),
            conv: mine(share.conv),
            gated: mine(share.gated),
            wy: mine(share.mixer_work),
            mixed0: heads(0),
            mixed1: heads(1),
            mixed2: heads(2),
            mixed3: heads(3),
            x: routed(share.latent),
            ids: routed(share.ids),
            gains: routed(share.gains),
            w1: group("w1.weight"),
            s1: group("w1.weight_scale"),
            w2: group("w2.weight"),
            s2: group("w2.weight_scale"),
            mid: routed(share.mid),
            shares0: sums(0),
            shares1: sums(1),
            shares2: sums(2),
            shares3: sums(3),
        }
        .into()
    }

    /// The last read of all rows on every card, for the head and the drafter.
    fn last(&self) -> Step {
        let share = self.share;
        let every = |card| Some(share.on(card, self.seen));
        state::NanoFinal {
            rank: self.rank(),
            cards: 4,
            stride: share.stride,
            box0: Some(share.peer(0)),
            box1: Some(share.peer(1)),
            box2: Some(share.peer(2)),
            box3: Some(share.peer(3)),
            rows: self.cut.rows,
            first: self.cut.first,
            own: self.cut.own,
            sizes: self.sizes,
            seen0: every(0),
            seen1: every(1),
            seen2: every(2),
            seen3: every(3),
        }
        .into()
    }
}
