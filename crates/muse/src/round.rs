// SPDX-License-Identifier: Apache-2.0
//! The steps of a round, one after the other.

use crate::{Proposal, draft};
use crate::memory::{Layer, Memory, ROUND, Sheet};
use crate::sizes::{Reach, Sizes};
use doors::{Launch, Spot, attention, draw, head, multiply, norm};
use layers::{Matrix, Pieces, Projection, dice::Route};
use model::Step;

/// Which rows of a group want a word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Asks {
    /// None: the prompt goes on behind them.
    Nobody,
    /// The last one: the prompt ends here.
    Last,
    /// All of them: a word and drafts behind it.
    All,
}

/// Three ways through the same layers. `route`: how the rows that ask come to their words from their scores.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    Tower(crate::eyes::Pass),
    Pictures { base: Box<Shape>, pass: crate::eyes::Pass },
    /// Sparse operations are launched only for the orders that requested them.
    Scored { base: Box<Shape>, changes: i32, masks: i32, logs: i32 },
    /// One group of 1 to 8 rows: a chat that writes alone. One row that asks is always `All`, so that a shape has one name.
    Alone { rows: i32, asks: Asks, route: Route, drafts: Proposal },
    /// Up to 64 rows in groups: several chats, or the end of a prompt. `asks`: the rows that want a word.
    Groups { rows: i32, groups: i32, asks: Vec<i32>, route: Route, drafts: Proposal },
    /// A pass over prompts.
    Pass { chats: Vec<Look>, asks: Vec<i32>, route: Route, drafts: Proposal },
}

/// One chat in a pass over prompts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Look {
    /// Its line in the tables.
    pub line: u8,
    /// Its rows in this pass, and all it has when the pass is over.
    pub rows: i32,
    pub length: i32,
    /// So many of its first rows lie further back than the drafter's window reaches when the prompt has been read.
    pub gone: i32,
}

/// The multiplies for up to so many rows sum a row to the same bits whoever stands beside it. Those for more rows sum it in another order.
/// It must not be less than the rows of a round, whose words hang on no neighbour.
pub(crate) const FEW: i32 = 80;
const _: () = assert!(FEW >= ROUND as i32);

impl Shape {
    pub fn rows(&self) -> i32 {
        match self {
            Shape::Tower(_) => 0,
            Shape::Pictures { base, .. } | Shape::Scored { base, .. } => base.rows(),
            Shape::Alone { rows, .. } | Shape::Groups { rows, .. } => *rows,
            Shape::Pass { chats, .. } => chats.iter().map(|chat| chat.rows).sum(),
        }
    }

    pub fn asking(&self) -> Vec<i32> {
        match self {
            Shape::Tower(_) => vec![],
            Shape::Pictures { base, .. } | Shape::Scored { base, .. } => base.asking(),
            Shape::Alone { asks: Asks::Nobody, .. } => vec![],
            Shape::Alone { rows, asks: Asks::Last, .. } => vec![rows - 1],
            Shape::Alone { rows, asks: Asks::All, .. } => (0..*rows).collect(),
            Shape::Groups { asks, .. } | Shape::Pass { asks, .. } => asks.clone(),
        }
    }

    pub fn drafts(&self) -> Proposal {
        match self {
            Shape::Tower(_) => Proposal::None,
            Shape::Pictures { base, .. } | Shape::Scored { base, .. } => base.drafts(),
            Shape::Alone { drafts, .. } | Shape::Groups { drafts, .. } | Shape::Pass { drafts, .. } => *drafts,
        }
    }

    pub fn route(&self) -> Route {
        match self {
            Shape::Tower(_) => Route::Greedy,
            Shape::Pictures { base, .. } | Shape::Scored { base, .. } => base.route(),
            Shape::Alone { route, .. } | Shape::Groups { route, .. } | Shape::Pass { route, .. } => *route,
        }
    }
}

/// Some rows of a round that stand behind each other.
#[derive(Clone, Copy)]
struct Rows {
    from: i32,
    count: i32,
}

impl Rows {
    /// Their part of a place where each row of the round has so many half numbers.
    fn of(self, place: Spot, columns: i32) -> Spot {
        let bytes = |rows: i32| 2 * rows as u64 * columns as u64;
        place.part(bytes(self.from), bytes(self.count))
    }
    /// And where each row has one whole number.
    fn number(self, place: Spot) -> Spot {
        place.part(4 * self.from as u64, 4 * self.count as u64)
    }
}

struct Round<'a> {
    sizes: &'a Sizes,
    memory: &'a Memory,
    shape: &'a Shape,
    steps: Vec<Step>,
    counts: [i32; 3],
}

/// ```text
/// words -> rows of the table -> norm without weights -> past;  norm of the first layer -> hidden
/// each layer:  Q, gate, K, V -> attention with its gate -> O -> norm, onto past, norm -> gate and up -> down -> norm, onto past, norm of the next layer
/// at the end:  the rows that ask -> scores -> the best word, or one that is drawn
/// ```
/// Behind the keys and values of the last layer only the rows that ask go on.
pub fn steps(sizes: &Sizes, memory: &Memory, shape: &Shape) -> Vec<Step> {
    if let Shape::Tower(pass) = shape {
        return memory.eyes.as_ref().expect("picture weights").steps(*pass);
    }
    let (shape, picture) = match shape {
        Shape::Pictures { base, pass } => (base.as_ref(), Some(*pass)),
        _ => (shape, None),
    };
    let (shape, counts) = match shape {
        Shape::Scored { base, changes, masks, logs } => (base.as_ref(), [*changes, *masks, *logs]),
        _ => (shape, [0; 3]),
    };
    let mut round = Round { sizes, memory, shape, steps: vec![], counts };
    let all = Rows { from: 0, count: shape.rows() };
    let asks = shape.asking();
    round.first(all);
    if let Some(pass) = picture {
        round.steps.extend(memory.eyes.as_ref().expect("picture weights").steps(pass));
    }
    let (mut windows, mut alls) = (0, 0);
    let taps = memory.draft.as_ref().filter(|_| draft::unseen(shape) < shape.rows());
    for (k, layer) in memory.layers.iter().enumerate() {
        let next = memory.layers.get(k + 1);
        let on = match asks[..] {
            _ if next.is_some() => Some(all),
            [] => None,
            [row] => Some(Rows { from: row, count: 1 }),
            _ => Some(all),
        };
        let kv = match layer.reach {
            Reach::Window => &mut windows,
            Reach::All => &mut alls,
        };
        round.attention(layer, *kv, all, on);
        *kv += 1;
        if let Some(rows) = on {
            round.behind_attention(layer, rows);
            round.mlp(layer, next, rows);
            if let Some(d) = taps {
                draft::tap(&mut round.steps, &d.work, k, rows.count, memory.work.past);
            }
        }
    }
    if !asks.is_empty() {
        round.words(&asks);
    }
    if let Some(d) = &memory.draft {
        draft::finish(&mut round.steps, memory, d, shape, asks.len() as i32);
    }
    let mut steps = match &memory.mesh {
        Some(mesh) => mesh.join(round.steps, &memory.pieces),
        None => round.steps,
    };
    // Choose only products left standing after the mesh combined exchange and multiply.
    if shape.rows() >= 1024 && memory.work.lt.is_some() {
        for step in &mut steps {
            if let Step::Run(job) = step {
                choose_product(job, &memory.work);
            }
        }
    }
    steps
}

// MEASURED on V100 at 185 W, 2026-12-29. Only shapes winning every paired lap.
fn choose_product(job: &mut Launch, work: &crate::memory::Work) {
    use multiply::{LtPlain, LtSilu, LtSplit};
    *job = match (*job, work.lt, work.lt_split) {
        (Launch::MultiplyTallPlain(d), Some(space), _) if d.columns == 6656 && matches!((d.width, d.rows), (4096, 1024..=4096) | (19968, 2048..=4096)) => {
            let multiply::TallPlain { rows, width, columns, scale, codes, scales, input, output } = d;
            let expanded = space.part(0, LtPlain::expanded_bytes(columns, width).unwrap());
            Launch::MultiplyLtPlain(LtPlain { rows, width, columns, scale, codes, scales, input, expanded, output })
        }
        (Launch::MultiplyTallSplit(d), _, Some(space)) if d.width == 6656 && d.rows == 4096 && (d.columns, d.kv_columns) == (4096, 256) => {
            let multiply::TallSplit { rows, width, columns, kv_columns, scale, codes, scales, input, q, gate, k, v } = d;
            let expanded = space.part(0, LtSplit::expanded_bytes(columns, kv_columns, width).unwrap());
            let sums = space.part(expanded.bytes, LtSplit::sums_bytes(rows, columns, kv_columns).unwrap());
            Launch::MultiplyLtSplit(LtSplit { rows, width, columns, kv_columns, scale, codes, scales, input, expanded, sums, q, gate, k, v })
        }
        (Launch::MultiplyTallSilu(d), Some(all), _) if (d.width, d.columns, d.rows) == (6656, 19968, 4096) => {
            let multiply::TallSilu { rows, width, columns, scale, codes, scales, input, output } = d;
            let expanded = all.part(0, LtSilu::expanded_bytes(columns, width).unwrap());
            let sums = all.part(expanded.bytes, LtSilu::sums_bytes(rows, columns).unwrap());
            Launch::MultiplyLtSilu(LtSilu { rows, width, columns, scale, codes, scales, input, expanded, sums, output })
        }
        _ => return,
    };
}

pub(crate) fn draw_steps(sizes: &Sizes, memory: &Memory, shape: &Shape) -> Vec<Step> {
    let (shape, counts) = match shape {
        Shape::Scored { base, changes, masks, logs } => (base.as_ref(), [*changes, *masks, *logs]),
        _ => (shape, [0; 3]),
    };
    let mut round = Round { sizes, memory, shape, steps: Vec::with_capacity(5), counts };
    round.draw(shape.asking().len() as i32);
    match &memory.mesh {
        Some(mesh) => mesh.join(round.steps, &memory.pieces),
        None => round.steps,
    }
}

impl Round<'_> {
    fn put(&mut self, step: impl Into<Step>) {
        self.steps.push(step.into());
    }

    fn sheet(&self) -> &Sheet {
        if matches!(self.shape, Shape::Alone { .. }) { &self.memory.note } else { &self.memory.sheet }
    }

    fn first(&mut self, rows: Rows) {
        let (sizes, memory) = (self.sizes, self.memory);
        let table = match memory.table {
            crate::Table::Half(table) => {
                self.put(norm::FirstHalf {
                    rows: rows.count, words: 202240, eps: sizes.eps, word: self.sheet().word, table,
                    next: memory.layers[0].before_attention, past: memory.work.past, hidden: memory.work.hidden,
                });
                return;
            }
            crate::Table::Quantized(table) => table,
        };
        self.put(norm::First {
            rows: rows.count,
            width: sizes.width,
            words: sizes.columns,
            eps: sizes.eps,
            scale: table.scale[0],
            word: self.sheet().word,
            codes: table.codes,
            scales: table.scales,
            next: memory.layers[0].before_attention,
            past: memory.work.past,
            hidden: memory.work.hidden,
        });
    }

    /// One matrix; `rows` counts for both places.
    fn multiply(&mut self, rows: i32, matrix: Projection<1>, more: f32, (width, input): (i32, Spot), (columns, output): (i32, Spot)) {
        let Matrix { codes, scales, bases, scale: [scale] } = match matrix {
            Projection::Strips { codes, parts, encoding } => {
                let [factor] = encoding.factors();
                let eight = encoding.eight();
                if rows <= FEW {
                    self.put(multiply::TwelveRows { rows, width, columns, parts, eight, scale: factor * more, codes, input, output });
                    return;
                }
                let expanded = self.memory.work.twelve.expect("fp12 workspace");
                self.put(multiply::TwelvePlain { rows, width, columns, parts, eight, scale: factor * more, codes, input, expanded, output });
                return;
            }
            Projection::Panels(m) => m,
        };
        let scale = scale * more;
        if rows <= FEW {
            let parts = Pieces::best(width, columns);
            let (sums, met) = self.memory.pieces.places(parts);
            self.put(multiply::Plain { rows, width, columns, parts, scale, codes, scales, bases, input, sums, met, output });
        } else {
            self.put(multiply::TallPlain { rows, width, columns, scale, codes, scales, input, output });
        }
    }

    /// `kv`: the how-manieth layer of its reach this is. Keys and values of all rows are kept; `look`: the rows that go on behind it.
    fn attention(&mut self, layer: &Layer, kv: usize, all: Rows, look: Option<Rows>) {
        let (sizes, memory, sheet) = (self.sizes, self.memory, self.sheet().clone());
        let work = &memory.work;
        let (rows, width, columns, kv_columns) = (all.count, sizes.width, sizes.q(), sizes.kv());
        let (input, q, gate, k, v) = (all.of(work.hidden, width), work.q, work.gate, work.k, work.v);
        match layer.qgkv {
            Projection::Strips { codes, parts, encoding } => {
                let scale = encoding.factors();
                let space = work.twelve_split.expect("fp12 split workspace");
                let expanded = space.part(0, multiply::TwelveSplit::expanded_bytes(columns, kv_columns, width).unwrap());
                let sums = space.part(expanded.bytes, multiply::TwelveSplit::sums_bytes(rows, columns, kv_columns).unwrap());
                self.put(multiply::TwelveSplit { rows, width, columns, kv_columns, parts, scale, codes, input, expanded, sums, q, gate, k, v });
            }
            Projection::Panels(Matrix { codes, scales, bases, scale }) if rows <= FEW => {
                let parts = Pieces::best(width, 2 * (columns + kv_columns));
                let (sums, met) = memory.pieces.places(parts);
                self.put(multiply::Split { rows, width, columns, kv_columns, parts, scale, codes, scales, bases, input, sums, met, q, gate, k, v });
            }
            Projection::Panels(Matrix { codes, scales, scale, .. }) => {
                self.put(multiply::TallSplit { rows, width, columns, kv_columns, scale, codes, scales, input, q, gate, k, v });
            }
        }

        let (heads, kv_heads, eps, scale) = (sizes.heads, sizes.kv_heads, sizes.eps, sizes.attention);
        let (sums, output, family) = (work.sums, work.seen, sheet.family);
        let positions = memory.counting;
        let (pool, tables, places) = match layer.reach {
            Reach::Window => (&memory.window, &memory.window_tables, sheet.window),
            Reach::All => (&memory.common, &memory.common_tables, sheet.common),
        };
        let (slots, pages, keys, values) = (pool.slots(), tables.entries(), pool.keys[kv], pool.values[kv]);
        let (reach, angles) = (rows, sheet.angles);
        match self.shape {
            Shape::Tower(_) | Shape::Pictures { .. } | Shape::Scored { .. } => unreachable!("already unwrapped"),
            Shape::Alone { .. } => {
                let (length, table) = (sheet.length.part(0, 4), tables.lines.last().expect("a line for whoever is alone").spot);
                match layer.reach {
                    Reach::Window => self.put(attention::RoundWindow { rows, heads, kv_heads, slots, pages, reach, eps, scale, length, positions, places, table, family, angles, gate, k, v, q, keys, values, sums, output }),
                    Reach::All if sizes.cache == crate::Cache::Eight => self.put(attention::RoundEight { rows, heads, kv_heads, slots, pages, eps, scale, length, places, table, family, gate, k, v, q, keys, values, sums, output }),
                    Reach::All => self.put(attention::RoundAll { rows, heads, kv_heads, slots, pages, eps, scale, length, places, table, family, gate, k, v, q, keys, values, sums, output }),
                }
            }
            Shape::Groups { groups, .. } => {
                let (chats, lines, table) = (*groups, tables.lines.len() as i32, tables.all);
                let (starts, length, whose) = (sheet.starts, sheet.length, sheet.whose);
                match layer.reach {
                    Reach::Window => self.put(attention::RoundsWindow { rows, chats, tables: lines, heads, kv_heads, slots, pages, reach, eps, scale, starts, length, whose, positions, places, table, family, angles, gate, k, v, q, keys, values, sums, output }),
                    Reach::All if sizes.cache == crate::Cache::Eight => self.put(attention::RoundsEight { rows, chats, tables: lines, heads, kv_heads, slots, pages, eps, scale, starts, length, whose, places, table, family, gate, k, v, q, keys, values, sums, output }),
                    Reach::All => self.put(attention::RoundsAll { rows, chats, tables: lines, heads, kv_heads, slots, pages, eps, scale, starts, length, whose, places, table, family, gate, k, v, q, keys, values, sums, output }),
                }
            }
            Shape::Pass { chats, .. } => {
                match layer.reach {
                    Reach::Window => self.put(attention::KeepWindow { rows, kv_heads, slots, reach, eps, positions, places, angles, k, v, keys, values }),
                    Reach::All if sizes.cache == crate::Cache::Eight => self.put(attention::KeepEight { rows, kv_heads, slots, eps, places, k, v, keys, values }),
                    Reach::All => self.put(attention::KeepAll { rows, kv_heads, slots, eps, places, k, v, keys, values }),
                }
                let Some(look) = look else { return };
                let mut from = 0;
                for (number, chat) in chats.iter().enumerate() {
                    let these = Rows { from: from.max(look.from), count: (from + chat.rows).min(look.from + look.count) - from.max(look.from) };
                    from += chat.rows;
                    if these.count <= 0 {
                        continue;
                    }
                    let (rows, expected, table) = (these.count, chat.length, tables.lines[usize::from(chat.line)].spot);
                    let length = sheet.length.part(4 * number as u64, 4);
                    let (q, gate, output, positions) = (these.of(q, columns), these.of(gate, columns), these.of(output, columns), these.number(positions));
                    match layer.reach {
                        Reach::Window => self.put(attention::PromptWindow { rows, heads, kv_heads, slots, pages, reach, expected, eps, scale, length, positions, table, angles, q, gate, keys, values, sums, output }),
                        Reach::All if sizes.cache == crate::Cache::Eight => self.put(attention::PromptEight { rows, heads, kv_heads, slots, pages, expected, eps, scale, length, table, q, gate, keys, values, sums, output }),
                        Reach::All => self.put(attention::PromptAll { rows, heads, kv_heads, slots, pages, expected, eps, scale, length, table, q, gate, keys, values, sums, output }),
                    }
                }
            }
        }
    }

    fn behind_attention(&mut self, layer: &Layer, rows: Rows) {
        let (width, columns, work) = (self.sizes.width, self.sizes.q(), &self.memory.work);
        self.multiply(rows.count, layer.o, 1.0, (columns, rows.of(work.seen, columns)), (width, rows.of(work.hidden, width)));
        self.sandwich(rows, layer.after_attention, Some(layer.before_mlp));
    }

    fn mlp(&mut self, layer: &Layer, next: Option<&Layer>, on: Rows) {
        let (rows, width, columns, work) = (on.count, self.sizes.width, self.sizes.mlp, &self.memory.work);
        let (input, output) = (on.of(work.hidden, width), on.of(work.mlp, columns));
        match layer.gate_up {
            Projection::Strips { codes, parts, encoding } => {
                let scale = encoding.factors();
                let space = work.twelve.expect("fp12 workspace");
                let expanded = space.part(0, multiply::TwelveSilu::expanded_bytes(columns, width).unwrap());
                let sums = space.part(expanded.bytes, multiply::TwelveSilu::sums_bytes(rows, columns).unwrap());
                self.put(multiply::TwelveSilu { rows, width, columns, parts, eight: encoding.eight(), scale, codes, input, expanded, sums, output });
            }
            Projection::Panels(Matrix { codes, scales, bases, scale }) if rows <= FEW => {
                let parts = Pieces::best(width, 2 * columns);
                let (sums, met) = self.memory.pieces.places(parts);
                self.put(multiply::Silu { rows, width, columns, parts, scale, codes, scales, bases, input, sums, met, output });
            }
            Projection::Panels(Matrix { codes, scales, scale, .. }) => {
                self.put(multiply::TallSilu { rows, width, columns, scale, codes, scales, input, output });
            }
        }
        self.multiply(rows, layer.down, 1.0, (columns, output), (width, input));
        self.sandwich(on, layer.after_mlp, next.map(|next| next.before_attention));
    }

    /// What a part gave is normed and added to the rows that go past it; the sum is normed for what comes next. The last norm of all counts its weights as they are,
    /// all others as one more. `next`: the norm in front of the next part; none behind the last one, where the last norm stands.
    fn sandwich(&mut self, rows: Rows, post: Spot, next: Option<Spot>) {
        let (sizes, memory) = (self.sizes, self.memory);
        self.put(norm::Sandwich {
            rows: rows.count,
            width: sizes.width,
            post_eps: sizes.post_eps,
            next_eps: sizes.eps,
            next_gemma: next.is_some(),
            hidden: rows.of(memory.work.hidden, sizes.width),
            past: rows.of(memory.work.past, sizes.width),
            post,
            next: next.unwrap_or(memory.last_norm),
        });
    }

    fn words(&mut self, asks: &[i32]) {
        let (sizes, memory) = (self.sizes, self.memory);
        let (work, width, columns, rows) = (&memory.work, sizes.width, sizes.columns, asks.len() as i32);
        let together = asks.windows(2).all(|two| two[1] == two[0] + 1);
        let input = if together {
            Rows { from: asks[0], count: rows }.of(work.hidden, width)
        } else {
            for (to, from) in asks.iter().enumerate() {
                let row = |from: i32, place| Rows { from, count: 1 }.of(place, width);
                self.put(Step::Copy { to: row(to as i32, work.asking), from: row(*from, work.hidden) });
            }
            work.asking
        };
        let (words, scores, drawn) = (sizes.words, work.scores, memory.best);
        self.multiply(rows, memory.head, sizes.output, (width, input), (columns, scores));
        self.put(head::Capped { rows, columns, words, cap: sizes.cap, scores, found: work.found, best: drawn });
        self.draw(rows);
    }

    fn draw(&mut self, rows: i32) {
        let (memory, words, columns) = (self.memory, self.sizes.words, self.sizes.columns);
        let (scores, tiles, dice, drawn) = (memory.work.scores, memory.work.tiles, self.sheet().dice, memory.best);
        let [changes, masks, logs] = self.counts;
        let extra = &memory.extra;
        if changes != 0 {
            self.put(draw::Adjust { rows, columns, words, first: 0, count: changes, changes: extra.changes, scores });
        }
        if masks != 0 {
            self.put(draw::Mask { rows, columns, words, first: 0, count: masks, which: extra.which, allowed: extra.allowed, scores });
        }
        match self.shape.route() {
            Route::Greedy => (),
            Route::Bounded => {
                self.put(draw::Tiles { rows, columns, words, first: 0, scores, best: tiles });
                self.put(draw::Choose { rows, columns, words, parts: 1, best: tiles, dice, drawn });
            }
            Route::Full => self.put(draw::Pick { rows, columns, words, parts: 1, scores, dice, board: tiles, drawn }),
        }
        if logs != 0 {
            self.put(draw::Logprobs { rows, columns, words, parts: 1, count: logs, requests: extra.requests, scores, dice, drawn, logs: extra.logs });
        }
    }
}
