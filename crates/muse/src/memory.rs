// SPDX-License-Identifier: Apache-2.0
//! How the model lies on a card: weights, what a round needs, tables, and all the rest for pages of keys and values.

use crate::{Pages, draft, mesh::Mesh};
use crate::round::FEW;
use crate::sizes::{Cache, Reach, Sizes, WINDOW};
use doors::{On, Spot, attention, draw, head, multiply, norm};
use layers::{Angles, Matrix, Pieces, Pool, Projection, Tables, Weights, dice};
use model::{Lay, Plan};
use pack::Head;
use units::{PAGE, Pos};

/// Rows that belong together in a round: a word and its drafts.
pub const GROUP: u32 = 8;
/// Rows of the largest round, all chats together.
pub const ROUND: u32 = 64;
/// Rows of the longest pass over prompts that a card can have work space for.
pub const PASS: u32 = 8192;

/// Rows of a pass if nobody asks for another length. The longer one saves waiting times between cards and costs room for chats.
/// MEASURED on V100s, 8,192 words in one pass against two: on four cards 1.680 s against 1.709, on two 3.180 against 3.208, on one 6.011 against 6.030; and
/// 84,000, 94,000 and 68,000 words less room.
pub fn usual_pass(cards: usize) -> u32 {
    if cards >= 4 { PASS } else { PASS / 2 }
}

/// Left free on the card. MEASURED on four V100s: the driver takes 154 MiB of it for its own things and the rounds that are recorded at the start, and 1.8 MiB for each of
/// the up to 128 that are recorded later (`KEPT` in the runner). 96 MiB stay free (`LEFT` there).
const FREE: u64 = 512 << 20;

/// The weights of one layer.
#[derive(Clone, Debug)]
pub struct Layer {
    pub reach: Reach,
    pub before_attention: Spot,
    /// Q, gate, K, V.
    pub qgkv: Projection<4>,
    pub o: Projection<1>,
    pub after_attention: Spot,
    pub before_mlp: Spot,
    /// Gate, up.
    pub gate_up: Projection<2>,
    pub down: Projection<1>,
    pub after_mlp: Spot,
}

/// What the host tells a round, in one piece.
#[derive(Clone, Debug)]
pub struct Sheet {
    pub all: Spot,
    pub word: Spot,
    /// Where each row's keys and values go, in the pages of the layers that keep all, and of those with a window; -1: nowhere.
    pub common: Spot,
    pub window: Spot,
    /// Which rows of its group each row sees.
    pub family: Spot,
    /// The first row of each group, and behind the last group the number of rows.
    pub starts: Spot,
    /// The rows of its chat up to the end of each group, or of each chat's part of a pass.
    pub length: Spot,
    /// The line in the tables of each group's chat.
    pub whose: Spot,
    /// How each row that asks draws its word.
    pub dice: Spot,
    pub angles: Spot,
}

/// Where the rows are between two steps.
#[derive(Clone, Debug)]
pub struct Work {
    pub lt: Option<Spot>,
    pub lt_split: Option<Spot>,
    pub twelve: Option<Spot>,
    pub twelve_split: Option<Spot>,
    pub past: Spot,
    pub hidden: Spot,
    pub q: Spot,
    pub gate: Spot,
    pub k: Spot,
    pub v: Spot,
    pub sums: Spot,
    pub seen: Spot,
    pub mlp: Spot,
    /// Rows that ask, if they do not stand together.
    pub asking: Spot,
    pub scores: Spot,
    pub found: Spot,
    /// The best 64 of every 4,096 scores.
    pub tiles: Spot,
}

/// What the room of a card is divided for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Need {
    /// The most rows of a chat.
    pub longest: Pos,
    /// So many chats have an answer under way at the same time.
    pub chats: u8,
    /// Rows of the longest pass over prompts, from a group to `PASS`.
    pub pass: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum Table {
    Quantized(Matrix<1>),
    Half(Spot),
}

#[derive(Clone, Debug)]
pub struct Memory {
    pub eyes: Option<std::sync::Arc<crate::eyes::Eyes>>,
    pub plan: Plan,
    pub(crate) mesh: Option<Mesh>,
    /// Rows of the longest pass.
    pub pass: u32,
    pub table: Table,
    pub(crate) replicated: Option<Spot>,
    pub layers: Vec<Layer>,
    pub last_norm: Spot,
    pub head: Projection<1>,
    /// 0, 1, 2 ...: row r of a round has the angles number r of its letter.
    pub counting: Spot,
    /// For a group that is alone, and for everything else.
    pub note: Sheet,
    pub sheet: Sheet,
    pub work: Work,
    pub pieces: Pieces,
    /// The word of each row that asks.
    pub best: Spot,
    pub extra: Extra,
    pub common: Pool,
    pub window: Pool,
    /// Where the pages of each slot's chat are, a line a slot. The last line belongs to the group that is alone, so that its rounds always look at the same place.
    pub common_tables: Tables,
    pub window_tables: Tables,
    pub(crate) draft: Option<draft::DraftMemory>,
}

// The replicated suffix follows every private matrix and includes the final pack alignment.
pub(crate) fn resident(head: &Head) -> u64 {
    if head.rank.count() > 1 && let Some(w) = head.tensors.last()
        && w.name == "embed_tokens.weight" && w.layout == pack::Layout::Fp16 {
        return w.offset as u64;
    }
    head.data_bytes as u64
}

/// Bytes the pages cost, by their numbers.
fn common_bytes(sizes: &Sizes) -> u64 {
    let layers = sizes.count(Reach::All);
    match sizes.cache {
        Cache::Half => Pool::page_bytes(layers, sizes.kv_heads),
        Cache::Eight => 2 * layers as u64 * u64::from(PAGE) * sizes.kv_heads as u64 * 144,
    }
}

fn pool_bytes(sizes: &Sizes, pages: Pages, drafts: bool) -> u64 {
    let window = Pool::page_bytes(sizes.count(Reach::Window), sizes.kv_heads);
    u64::from(pages.common) * common_bytes(sizes) + u64::from(pages.window) * (window + if drafts { Pool::page_bytes(5, sizes.heads / 4) } else { 0 })
}

/// Bytes of everything else beside the weights: a round's places, tables, and what is lost between places.
fn other_bytes(sizes: &Sizes, head: &Head, need: Need, drafts: bool) -> u64 {
    let mut lay = Lay::default();
    let places = Places::new(&mut lay, sizes, need, drafts, head);
    Mesh::lay(&mut lay, sizes, head.rank, need, drafts, places.answer, places.extra.logs.bytes);
    lay.used() + (2 << 20) // to the next whole page of memory
}

/// The pages of a window that begins in the middle of one, with a group behind it.
const WINDOW_PAGES: u32 = (WINDOW + GROUP).div_ceil(PAGE) + 1;

/// So many windows if nobody says otherwise: two for each chat that can write, and as many more as a fifth of the room for chats holds. A chat whose window is gone
/// is read again when it goes on, so a card with much room keeps more of them.
pub fn windows(sizes: &Sizes, head: &Head, room: u64, need: Need, drafts: bool) -> u32 {
    let taken = resident(head) + FREE + other_bytes(sizes, head, need, drafts);
    let each = pool_bytes(sizes, Pages { common: 0, window: WINDOW_PAGES }, drafts);
    (2 * u32::from(need.chats)).max((room.saturating_sub(taken) / 5 / each) as u32)
}

/// `windows`: so many chats, writing or waiting for their next turn, can have their windows here.
fn base(sizes: &Sizes, head: &Head, windows: u32, need: Need, drafts: bool) -> Result<(u32, u64), String> {
    if windows == 0 {
        return Err("a chat needs at least one window".into());
    }
    // and one pass over prompts for all of them
    let window = windows.checked_mul(WINDOW_PAGES).and_then(|pages| pages.checked_add(need.pass.div_ceil(PAGE))).ok_or("too many window pages")?;
    let bytes = FREE + other_bytes(sizes, head, need, drafts) + pool_bytes(sizes, Pages { common: 0, window }, drafts);
    Ok((window, bytes))
}

pub fn stage_tower(sizes: &Sizes, head: &Head, room: u64, windows: u32, need: Need, drafts: bool, requested: Option<Pos>) -> Result<bool, String> {
    let (_, bytes) = base(sizes, head, windows, need, drafts)?;
    let rows = requested.map_or(WINDOW, |n| n.0.max(WINDOW));
    let minimum = Pages { common: rows.div_ceil(PAGE), window: 0 };
    Ok(room < bytes + resident(head) + pool_bytes(sizes, minimum, drafts))
}

pub fn pages(sizes: &Sizes, head: &Head, room: u64, windows: u32, need: Need, drafts: bool, groups: Option<&crate::eyes::Groups>) -> Result<Pages, String> {
    let (window, bytes) = base(sizes, head, windows, need, drafts)?;
    let mut pages = Pages { common: 0, window };
    let taken = bytes + groups.map_or_else(|| resident(head), |g| g.start + g.scratch);
    let left = room.checked_sub(taken).ok_or_else(|| format!("{room} bytes are free on the card, {taken} are needed before a chat has a page"))?;
    pages.common = u32::try_from(left / common_bytes(sizes)).map_err(|_| "more pages than can be counted")?;
    if pages.common * PAGE < WINDOW {
        return Err(format!("only {} pages would be left for chats", pages.common));
    }
    Ok(pages)
}

impl Sheet {
    fn new(lay: &mut Lay, rows: u32, groups: u32) -> Self {
        let numbers = |count: u32| u64::from(count.next_multiple_of(4)) * 4;
        let sizes = [numbers(rows), numbers(rows), numbers(rows), numbers(rows.min(ROUND)), numbers(groups + 1), numbers(groups), numbers(groups), dice::bytes(rows.min(ROUND).into()), Angles::bytes(rows.into())];
        let all = lay.take(sizes.iter().sum());
        let mut at = 0;
        let [word, common, window, family, starts, length, whose, dice, angles] = sizes.map(|bytes| {
            at += bytes;
            all.part(at - bytes, bytes)
        });
        Sheet { all, word, common, window, family, starts, length, whose, dice, angles }
    }
}

/// Only occupied prefixes travel with a letter. The desk reserves changes
/// across the whole pass, with room for at least one full vocabulary.
#[derive(Clone, Debug)]
pub struct Extra {
    pub changes: Spot,
    pub which: Spot,
    pub allowed: Spot,
    pub requests: Spot,
    pub logs: Spot,
}

impl Extra {
    fn inputs(&self) -> [Spot; 4] { [self.changes, self.which, self.allowed, self.requests] }
}

/// What a round needs besides weights and pages.
struct Places {
    counting: Spot,
    note: Sheet,
    sheet: Sheet,
    work: Work,
    pieces: Pieces,
    answer: Spot,
    draft: Option<draft::Work>,
    extra: Extra,
    common_tables: Tables,
    window_tables: Tables,
}

impl Places {
    fn new(lay: &mut Lay, sizes: &Sizes, need: Need, drafts: bool, head: &Head) -> Self {
        // a round of several chats goes through the same places
        let rows = need.pass.max(ROUND);
        let (round, pass, lines) = (ROUND as i32, rows as i32, usize::from(need.chats) + 1);
        let half = |rows, columns| norm::Rms::output_bytes(rows, columns);
        let mut sums = attention::RoundsWindow::sums_bytes(round).max(attention::PromptWindow::sums_bytes());
        if drafts {
            sums = sums.max(doors::draft::Look::sums_bytes(16, 4));
        }
        let from = lay.used().next_multiple_of(256);
        let past = lay.fit(half(pass, sizes.width));
        let hidden = lay.fit(half(pass, sizes.width));
        // Lt itself uses zero workspace. O uses seen, but can borrow scores,
        // Q/G/K/V and attention sums. Gate and down can borrow seen as well.
        let mut product = lay.clone();
        // O, gate and down can borrow the Q/G/K/V rows. Split writes those
        // rows, so it borrows the later attention workspace instead.
        let has = |suffix: &str| head.tensors.iter().any(|w| matches!(w.layout, pack::Layout::Fp12 { .. } | pack::Layout::Qpn8Strips) && w.name.ends_with(suffix));
        let plain = |width| {
            let matrix = multiply::TwelvePlain::expanded_bytes(sizes.width, width).unwrap();
            let sums = if head.rank.count() > 1 && pass > FEW { multiply::TwelveDeal::sums_bytes(pass).unwrap() } else { 0 };
            matrix + sums
        };
        let mut bytes = 0;
        if has(".o_proj.weight") { bytes = plain(sizes.q()); }
        if has(".down_proj.weight") { bytes = bytes.max(plain(sizes.mlp)); }
        if has(".mlp.gate_proj.weight") {
            let matrix = multiply::TwelveSilu::expanded_bytes(sizes.mlp, sizes.width).unwrap();
            bytes = bytes.max(matrix + multiply::TwelveSilu::sums_bytes(pass, sizes.mlp).unwrap());
        }
        let mut exact = lay.clone();
        let twelve = (bytes != 0).then(|| exact.take(bytes));
        let lt = match head.rank.count() {
            1 if pass >= 4096 => {
                let matrix = multiply::LtSilu::expanded_bytes(sizes.mlp, sizes.width).unwrap();
                let sums = multiply::LtSilu::sums_bytes(4096, sizes.mlp).unwrap();
                Some(product.take(matrix + sums))
            }
            1 if pass >= 2048 => Some(product.fit(multiply::LtPlain::expanded_bytes(sizes.width, sizes.mlp))),
            1 if pass >= 1024 => Some(product.fit(multiply::LtPlain::expanded_bytes(sizes.width, sizes.q()))),
            _ => None,
        };
        let scores = multiply::TallPlain::output_bytes(round, sizes.columns);
        let early = lt.map(|_| lay.fit(scores));
        let q = lay.fit(half(pass, sizes.q()));
        let gate = lay.fit(half(pass, sizes.q()));
        let k = lay.fit(half(pass, sizes.kv()));
        let v = lay.fit(half(pass, sizes.kv()));
        let mut split = lay.clone();
        let twelve_split = has(".q_proj.weight").then(|| {
            let matrix = multiply::TwelveSplit::expanded_bytes(sizes.q(), sizes.kv(), sizes.width).unwrap();
            split.take(matrix + multiply::TwelveSplit::sums_bytes(pass, sizes.q(), sizes.kv()).unwrap())
        });
        let sums = lay.fit(sums);
        if exact.used() > lay.used() { *lay = exact; }
        let seen = lay.fit(half(pass, sizes.q()));
        if split.used() > lay.used() { *lay = split; }
        if product.used() > lay.used() {
            *lay = product;
        }
        let mlp = if head.pictures {
            crate::eyes::scratch(lay, from, u64::from(rows), half(pass, sizes.mlp).unwrap(), half(round, sizes.mlp).unwrap())
        } else { lay.fit(half(pass, sizes.mlp)) };
        let asking = lay.fit(half(round, sizes.width));
        let scores = early.unwrap_or_else(|| lay.fit(scores));
        // Q/G/K/V run before attention or the MLP needs this region.
        let lt_split = (head.rank.count() == 1 && pass >= 4096).then(|| {
            let matrix = multiply::LtSplit::expanded_bytes(sizes.q(), sizes.kv(), sizes.width).unwrap();
            let bytes = multiply::LtSplit::sums_bytes(4096, sizes.q(), sizes.kv()).unwrap();
            let idle = Spot { bytes: mlp.end() - sums.at, ..sums };
            idle.part(0, matrix + bytes)
        });
        let work = Work {
            past, hidden, lt, lt_split, twelve, twelve_split, q, gate, k, v, sums, seen, mlp,
            asking, scores,
            found: lay.fit(head::Capped::found_bytes()),
            tiles: lay.fit(draw::Tiles::best_bytes(round, sizes.columns)),
        };
        let (width, q, mlp) = (sizes.width, sizes.q(), sizes.mlp);
        let few = |rows, width, columns| (rows, columns, Pieces::best(width, columns));
        let (qgkv, gate_up) = (2 * (q + sizes.kv()), 2 * mlp);
        let shared = head.rank.count() > 1;
        let mut matrices = vec![
            if shared { (FEW, qgkv, Pieces::in_a_block(qgkv / 32)) } else { few(FEW, width, qgkv) },
            if shared { (FEW, gate_up, Pieces::in_a_block(gate_up / 64)) } else { few(FEW, width, gate_up) },
            few(FEW, q, width),
            few(FEW, mlp, width),
            few(round, width, sizes.columns),
        ];
        if drafts {
            matrices.extend(draft::matrices(head.rank.count() as i32).into_iter().map(|(columns, parts)| (draft::BLOCKS, columns, parts)));
        }
        Places {
            pieces: Pieces::new(lay, &matrices),
            counting: lay.take(u64::from(rows) * 4),
            note: Sheet::new(lay, GROUP, 1),
            sheet: Sheet::new(lay, rows, ROUND),
            work,
            answer: if drafts { lay.take(draft::Work::ANSWER) } else { lay.fit(head::Capped::best_bytes(round)) },
            extra: Extra {
                logs: lay.fit(draw::Logprobs::logs_bytes(round)),
                requests: lay.fit(draw::Logprobs::requests_bytes(round)),
                changes: lay.fit(draw::Adjust::changes_bytes((desk::Batching::CHANGES as i32).max(sizes.words))),
                which: lay.fit(draw::Mask::which_bytes(round)),
                allowed: lay.fit(draw::Mask::allowed_bytes(round, sizes.words)),
            },
            draft: drafts.then(|| draft::Work::new(lay, pass)),
            common_tables: Tables::new(lay, need.longest, lines),
            window_tables: Tables::new(lay, need.longest, lines),
        }
    }
}

impl Memory {
    pub fn new(sizes: &Sizes, head: &Head, pages: Pages, need: Need) -> Result<Self, String> {
        let drafter = head.drafter.as_ref().map(|_| draft::DraftWeights::read(head, sizes)).transpose()?;
        Self::with(sizes, head, pages, need, drafter, None)
    }

    pub(crate) fn with(sizes: &Sizes, head: &Head, pages: Pages, need: Need, drafter: Option<draft::DraftWeights>, groups: Option<&crate::eyes::Groups>) -> Result<Self, String> {
        let mut lay = Lay::default();
        let device = lay.take(groups.map_or_else(|| resident(head), |g| g.start));
        let all = Spot { bytes: head.data_bytes as u64, ..device };
        let replicated = (all.bytes > device.bytes).then(|| Spot { on: On::Host, at: 0, bytes: all.bytes - device.bytes });
        let eyes = head.pictures.then(|| -> Result<_, String> {
            let mut eyes = crate::eyes::Eyes::read(head, all)?;
            eyes.all = device;
            if let Some(g) = groups {
                g.bind(&mut eyes, replicated.ok_or("missing shared picture weights")?, lay.take(g.scratch))?;
            }
            Ok(std::sync::Arc::new(eyes))
        }).transpose()?;
        let weights = Weights::new(head, all);
        let (width, q, kv, mlp) = (sizes.width, sizes.q(), sizes.kv(), sizes.mlp);
        let layers = sizes.layers.iter().enumerate().map(|(k, reach)| {
            let name = |part: &str| format!("layers.{k}.{part}.weight");
            let norm = |part: &str| weights.vector(&name(part), width);
            let one = |part: &str, columns, width| weights.projections([(&name(part), columns)], width);
            Ok(Layer {
                reach: *reach,
                before_attention: norm("input_layernorm")?,
                qgkv: weights.projections([(&name("self_attn.q_proj"), q), (&name("self_attn.gate_proj"), q), (&name("self_attn.k_proj"), kv), (&name("self_attn.v_proj"), kv)], width)?,
                o: one("self_attn.o_proj", width, q)?,
                after_attention: norm("post_attention_layernorm")?,
                before_mlp: norm("pre_feedforward_layernorm")?,
                gate_up: weights.projections([(&name("mlp.gate_proj"), mlp), (&name("mlp.up_proj"), mlp)], width)?,
                down: one("mlp.down_proj", width, mlp)?,
                after_mlp: norm("post_feedforward_layernorm")?,
            })
        }).collect::<Result<_, String>>()?;
        let words = sizes.columns * head.rank.count() as i32;
        let embedding = head.weight("embed_tokens.weight").map_err(|e| e.to_string())?;
        let table = match embedding.layout {
            pack::Layout::Fp16 => {
                if embedding.shape != [words as usize, width as usize] || words != 202240 || width != 6656 {
                    return Err("wrong shape of the FP16 Muse word table".into());
                }
                let offset = embedding.offset as u64;
                let bytes = embedding.bytes as u64;
                let place = match replicated {
                    Some(host) if offset >= device.bytes => host.part(offset - device.bytes, bytes),
                    Some(_) => return Err("the shared FP16 table must follow the tower".into()),
                    None if head.rank.count() == 1 => device.part(offset, bytes),
                    None => return Err("the shared FP16 word table must finish the pack".into()),
                };
                Table::Half(place)
            }
            _ => Table::Quantized(weights.rows("embed_tokens.weight", words, width)?),
        };
        let last_norm = weights.vector("norm.weight", width)?;
        let projection = weights.projections([("lm_head.weight", sizes.columns)], width)?;
        let Places { counting, note, sheet, work, pieces, answer, mut extra, draft, common_tables, window_tables } = Places::new(&mut lay, sizes, need, drafter.is_some(), head);
        let mesh = Mesh::lay(&mut lay, sizes, head.rank, need, drafter.is_some(), answer, extra.logs.bytes);
        let answer = if let Some(group) = &mesh {
            extra.logs = group.answer.part(answer.bytes, extra.logs.bytes);
            group.best
        } else { answer };
        let best = answer.part(0, draft::Work::BEST);
        let window = Pool::new(&mut lay, sizes.count(Reach::Window), sizes.kv_heads, pages.window);
        let allocate = match sizes.cache {
            Cache::Half => Pool::new,
            Cache::Eight => Pool::ink,
        };
        let common = allocate(&mut lay, sizes.count(Reach::All), sizes.kv_heads, pages.common);
        let draft = draft.zip(drafter).map(|(work, weights)| draft::DraftMemory { work, weights, window: Pool::new(&mut lay, 5, sizes.heads / 4, pages.window) });
        let numbers = (0..counting.bytes as i32 / 4).flat_map(i32::to_le_bytes).collect();
        let pools = [&common, &window].into_iter().flat_map(|pool| pool.keys.iter().chain(&pool.values).copied());
        let mut kept: Vec<_> = pools.chain(extra.inputs()).chain([note.all, sheet.all, common_tables.all, window_tables.all, pieces.met]).collect();
        // of the tables a letter says at most every line once
        let mut letter = note.all.bytes + sheet.all.bytes + common_tables.all.bytes + window_tables.all.bytes + 4096;
        if let Some(d) = &draft {
            kept.extend(d.window.keys.iter().chain(&d.window.values).copied());
            kept.extend([d.work.requests, d.work.angles]);
            letter += d.work.requests.bytes + d.work.angles.bytes;
        }
        if eyes.is_some() {
            letter += crate::eyes::Batch::limits().1 as u64;
        }
        letter += extra.inputs().iter().map(|s| s.bytes).sum::<u64>();
        assert_eq!(answer.end(), extra.logs.at);
        let answer = match &mesh {
            Some(group) => {
                kept.extend(group.boxes());
                group.answer
            }
            None => Spot { bytes: answer.bytes + extra.logs.bytes, ..answer },
        };
        kept.extend(replicated);
        let plan = Plan { here: lay.used(), weights: device, fixed: vec![(counting, numbers)], kept, letter, answer };
        Ok(Memory { eyes, plan, pass: need.pass, mesh, table, replicated, layers, last_norm, head: projection, counting, note, sheet, work, pieces, best, extra, common, window, common_tables, window_tables, draft })
    }
}
