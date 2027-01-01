// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/links/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Links {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    attend: unsafe extern "C" fn(*const RawAttend, Handle) -> i32,
    sum: unsafe extern "C" fn(*const RawSum, Handle) -> i32,
    sum_rows: unsafe extern "C" fn(*const RawSumRows, Handle) -> i32,
    sum_posted: unsafe extern "C" fn(*const RawSumPosted, Handle) -> i32,
    sandwich: unsafe extern "C" fn(*const RawSandwich, Handle) -> i32,
    finish: unsafe extern "C" fn(*const RawFinish, Handle) -> i32,
    keep: unsafe extern "C" fn(*const RawKeep, Handle) -> i32,
    inlet: unsafe extern "C" fn(*const RawInlet, Handle) -> i32,
    outlet: unsafe extern "C" fn(*const RawOutlet, Handle) -> i32,
    best: unsafe extern "C" fn(*const RawBest, Handle) -> i32,
    tiles: unsafe extern "C" fn(*const RawTiles, Handle) -> i32,
    scores: unsafe extern "C" fn(*const RawScores, Handle) -> i32,
    table: unsafe extern "C" fn(*const RawTable, Handle) -> i32,
    shift: unsafe extern "C" fn(*const RawShift, Handle) -> i32,
    remember: unsafe extern "C" fn(*const RawRemember, Handle) -> i32,
    look: unsafe extern "C" fn(*const RawLook, Handle) -> i32,
    rank: unsafe extern "C" fn(*const RawRank, Handle) -> i32,
    propose: unsafe extern "C" fn(*const RawPropose, Handle) -> i32,
    stage: unsafe extern "C" fn(*const RawStage, Handle) -> i32,
    receipt: unsafe extern "C" fn(*const RawReceipt, Handle) -> i32,
    stage_eight: unsafe extern "C" fn(*const RawStageEight, Handle) -> i32,
    receipt_multi: unsafe extern "C" fn(*const RawReceiptMulti, Handle) -> i32,
    deal: unsafe extern "C" fn(*const RawDeal, Handle) -> i32,
    own: unsafe extern "C" fn(*const RawOwn, Handle) -> i32,
    spread: unsafe extern "C" fn(*const RawSpread, Handle) -> i32,
    tap: unsafe extern "C" fn(*const RawTap, Handle) -> i32,
    features: unsafe extern "C" fn(*const RawFeatures, Handle) -> i32,
    qwen_sum: unsafe extern "C" fn(*const RawQwenSum, Handle) -> i32,
    qwen_best: unsafe extern "C" fn(*const RawQwenBest, Handle) -> i32,
    qwen_scores: unsafe extern "C" fn(*const RawQwenScores, Handle) -> i32,
    nano_wide: unsafe extern "C" fn(*const RawNanoWide, Handle) -> i32,
    nano_latent: unsafe extern "C" fn(*const RawNanoLatent, Handle) -> i32,
    carry: unsafe extern "C" fn(*const RawCarry, Handle) -> i32,
    six_settle: unsafe extern "C" fn(*const RawSixSettle, Handle) -> i32,
    host_settle: unsafe extern "C" fn(*const RawHostSettle, Handle) -> i32,
    six_gather: unsafe extern "C" fn(*const RawSixGather, Handle) -> i32,
    six_settle_tap: unsafe extern "C" fn(*const RawSixSettleTap, Handle) -> i32,
    host_settle_tap: unsafe extern "C" fn(*const RawHostSettleTap, Handle) -> i32,
    eight_settle: unsafe extern "C" fn(*const RawEightSettle, Handle) -> i32,
    eight_settle_tap: unsafe extern "C" fn(*const RawEightSettleTap, Handle) -> i32,
    eight_gather: unsafe extern "C" fn(*const RawEightGather, Handle) -> i32,
    qwen_out: unsafe extern "C" fn(*const RawQwenOut, Handle) -> i32,
    shuttle: unsafe extern "C" fn(*const RawShuttle, Handle) -> i32,
    qwen_long_out: unsafe extern "C" fn(*const RawQwenLongOut, Handle) -> i32,
    qwen_long_send: unsafe extern "C" fn(*const RawQwenLongSend, Handle) -> i32,
    qwen_long_gather: unsafe extern "C" fn(*const RawQwenLongGather, Handle) -> i32,
    qwen_long_reduce: unsafe extern "C" fn(*const RawQwenLongReduce, Handle) -> i32,
    qwen_share_heads: unsafe extern "C" fn(*const RawQwenShareHeads, Handle) -> i32,
    qwen_own_heads: unsafe extern "C" fn(*const RawQwenOwnHeads, Handle) -> i32,
    qwen_share_experts: unsafe extern "C" fn(*const RawQwenShareExperts, Handle) -> i32,
    qwen_long_mix: unsafe extern "C" fn(*const RawQwenLongMix, Handle) -> i32,
    qwen_first_mix: unsafe extern "C" fn(*const RawQwenFirstMix, Handle) -> i32,
    qwen_delta: unsafe extern "C" fn(*const RawQwenDelta, Handle) -> i32,
    qwen_indexed: unsafe extern "C" fn(*const RawQwenIndexed, Handle) -> i32,
    qwen_packed_out: unsafe extern "C" fn(*const RawQwenPackedOut, Handle) -> i32,
    qwen_pick: unsafe extern "C" fn(*const RawQwenPick, Handle) -> i32,
    qwen_lexical_gather: unsafe extern "C" fn(*const RawQwenLexicalGather, Handle) -> i32,
    qwen_rank: unsafe extern "C" fn(*const RawQwenRank, Handle) -> i32,
    qwen_project: unsafe extern "C" fn(*const RawQwenProject, Handle) -> i32,
    ink_mix: unsafe extern "C" fn(*const RawInkMix, Handle) -> i32,
    ink_exit_16: unsafe extern "C" fn(*const RawInkExit16, Handle) -> i32,
    ink_exit_32: unsafe extern "C" fn(*const RawInkExit32, Handle) -> i32,
    ink_exit_47: unsafe extern "C" fn(*const RawInkExit47, Handle) -> i32,
    twelve: unsafe extern "C" fn(*const RawTwelve, Handle) -> i32,
    attend_eight: unsafe extern "C" fn(*const RawAttendEight, Handle) -> i32,
}

impl Links {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "links")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("links", library.entry::<unsafe extern "C" fn() -> u64>("links_doors")?(), 0x07c6982dcda8f169)?;
            Ok(Self {
                why: library.entry("links_why")?,
                ready: library.entry("links_open")?,
                attend: library.entry("links_attend")?,
                sum: library.entry("links_sum")?,
                sum_rows: library.entry("links_sum_rows")?,
                sum_posted: library.entry("links_sum_posted")?,
                sandwich: library.entry("links_sandwich")?,
                finish: library.entry("links_finish")?,
                keep: library.entry("links_keep")?,
                inlet: library.entry("links_inlet")?,
                outlet: library.entry("links_outlet")?,
                best: library.entry("links_best")?,
                tiles: library.entry("links_tiles")?,
                scores: library.entry("links_scores")?,
                table: library.entry("links_table")?,
                shift: library.entry("links_shift")?,
                remember: library.entry("links_remember")?,
                look: library.entry("links_look")?,
                rank: library.entry("links_rank")?,
                propose: library.entry("links_propose")?,
                stage: library.entry("links_stage")?,
                receipt: library.entry("links_receipt")?,
                stage_eight: library.entry("links_stage_eight")?,
                receipt_multi: library.entry("links_receipt_multi")?,
                deal: library.entry("links_deal")?,
                own: library.entry("links_own")?,
                spread: library.entry("links_spread")?,
                tap: library.entry("links_tap")?,
                features: library.entry("links_features")?,
                qwen_sum: library.entry("links_qwen_sum")?,
                qwen_best: library.entry("links_qwen_best")?,
                qwen_scores: library.entry("links_qwen_scores")?,
                nano_wide: library.entry("links_nano_wide")?,
                nano_latent: library.entry("links_nano_latent")?,
                carry: library.entry("links_carry")?,
                six_settle: library.entry("links_six_settle")?,
                host_settle: library.entry("links_host_settle")?,
                six_gather: library.entry("links_six_gather")?,
                six_settle_tap: library.entry("links_six_settle_tap")?,
                host_settle_tap: library.entry("links_host_settle_tap")?,
                eight_settle: library.entry("links_eight_settle")?,
                eight_settle_tap: library.entry("links_eight_settle_tap")?,
                eight_gather: library.entry("links_eight_gather")?,
                qwen_out: library.entry("links_qwen_out")?,
                shuttle: library.entry("links_shuttle")?,
                qwen_long_out: library.entry("links_qwen_long_out")?,
                qwen_long_send: library.entry("links_qwen_long_send")?,
                qwen_long_gather: library.entry("links_qwen_long_gather")?,
                qwen_long_reduce: library.entry("links_qwen_long_reduce")?,
                qwen_share_heads: library.entry("links_qwen_share_heads")?,
                qwen_own_heads: library.entry("links_qwen_own_heads")?,
                qwen_share_experts: library.entry("links_qwen_share_experts")?,
                qwen_long_mix: library.entry("links_qwen_long_mix")?,
                qwen_first_mix: library.entry("links_qwen_first_mix")?,
                qwen_delta: library.entry("links_qwen_delta")?,
                qwen_indexed: library.entry("links_qwen_indexed")?,
                qwen_packed_out: library.entry("links_qwen_packed_out")?,
                qwen_pick: library.entry("links_qwen_pick")?,
                qwen_lexical_gather: library.entry("links_qwen_lexical_gather")?,
                qwen_rank: library.entry("links_qwen_rank")?,
                qwen_project: library.entry("links_qwen_project")?,
                ink_mix: library.entry("links_ink_mix")?,
                ink_exit_16: library.entry("links_ink_exit_16")?,
                ink_exit_32: library.entry("links_ink_exit_32")?,
                ink_exit_47: library.entry("links_ink_exit_47")?,
                twelve: library.entry("links_twelve")?,
                attend_eight: library.entry("links_attend_eight")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("links_open", (self.ready)(queue), self.why) }
    }
}

/// The local slice of the full round, with the same reduction order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attend {
    /// 1..=64
    pub rows: i32,
    /// 1..=64
    pub chats: i32,
    /// 1..=256
    pub tables: i32,
    /// 8..=16
    pub heads: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=8388608
    pub pages: i32,
    /// 0..=134217728
    pub reach: i32,
    pub eps: f32,
    pub scale: f32,
    /// read: i32 [chats + 1], at a multiple of 4; may be missing
    pub starts: Option<Spot>,
    /// read: i32 [chats], at a multiple of 4
    pub length: Spot,
    /// read: i32 [chats], at a multiple of 4; may be missing
    pub whose: Option<Spot>,
    /// read: i32 [rows], at a multiple of 4; may be missing
    pub positions: Option<Spot>,
    /// read: i32 [rows], at a multiple of 4
    pub places: Spot,
    /// read: i32 [tables][pages], at a multiple of 4
    pub table: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub family: Spot,
    /// read: f32 [reach][128], at a multiple of 16; may be missing
    pub angles: Option<Spot>,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [rows][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [rows][heads][128], at a multiple of 16
    pub q: Spot,
    /// read and written: half [slots][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][128], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [rows][heads][40][67], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
    /// 0..=32768
    pub soon_width: i32,
    /// read: u4 [6656][soon_width], at a multiple of 16; may be missing
    pub soon_codes: Option<Spot>,
    /// read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing
    pub soon_scales: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawAttend {
    rows: i32,
    chats: i32,
    tables: i32,
    heads: i32,
    slots: i32,
    pages: i32,
    reach: i32,
    eps: f32,
    scale: f32,
    starts: u64,
    length: u64,
    whose: u64,
    positions: u64,
    places: u64,
    table: u64,
    family: u64,
    angles: u64,
    gate: u64,
    k: u64,
    v: u64,
    q: u64,
    keys: u64,
    values: u64,
    sums: u64,
    output: u64,
    soon_width: i32,
    soon_codes: u64,
    soon_scales: u64,
}
const _: () = assert!(size_of::<RawAttend>() == 192 && std::mem::offset_of!(RawAttend, soon_scales) == 184);

impl Attend {
    pub const NAME: &'static str = "links_attend";

    /// So many bytes `starts` has; none if the numbers make no size.
    pub fn starts_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[plus(whole(chats), whole(1))])
    }

    /// So many bytes `length` has; none if the numbers make no size.
    pub fn length_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `whose` has; none if the numbers make no size.
    pub fn whose_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(tables: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(tables), whole(pages)])
    }

    /// So many bytes `family` has; none if the numbers make no size.
    pub fn family_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(reach: i32) -> Option<u64> {
        bytes(32, &[whole(reach), whole(128)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(128)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(heads), whole(40), whole(67)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `soon_codes` has; none if the numbers make no size.
    pub fn soon_codes_bytes(soon_width: i32) -> Option<u64> {
        bytes(4, &[whole(6656), whole(soon_width)])
    }

    /// So many bytes `soon_scales` has; none if the numbers make no size.
    pub fn soon_scales_bytes(soon_width: i32) -> Option<u64> {
        bytes(8, &[whole(6656), over(whole(soon_width), whole(16))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("chats", &[self.chats], 1..=64)?;
        range("tables", &[self.tables], 1..=256)?;
        range("heads", &[self.heads], 8..=16)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        range("reach", &[self.reach], 0..=134217728)?;
        self.starts.map_or(Ok(()), |spot| spot.takes("starts", Self::starts_bytes(self.chats), 4))?;
        self.length.takes("length", Self::length_bytes(self.chats), 4)?;
        self.whose.map_or(Ok(()), |spot| spot.takes("whose", Self::whose_bytes(self.chats), 4))?;
        self.positions.map_or(Ok(()), |spot| spot.takes("positions", Self::positions_bytes(self.rows), 4))?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.tables, self.pages), 4)?;
        self.family.takes("family", Self::family_bytes(self.rows), 4)?;
        self.angles.map_or(Ok(()), |spot| spot.takes("angles", Self::angles_bytes(self.reach), 16))?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows, self.heads), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        range("soon_width", &[self.soon_width], 0..=32768)?;
        self.soon_codes.map_or(Ok(()), |spot| spot.takes("soon_codes", Self::soon_codes_bytes(self.soon_width), 16))?;
        self.soon_scales.map_or(Ok(()), |spot| spot.takes("soon_scales", Self::soon_scales_bytes(self.soon_width), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.starts.map(|spot| (Use::In, "starts", spot.first(Self::starts_bytes(self.chats)))),
            Some((Use::In, "length", self.length.first(Self::length_bytes(self.chats)))),
            self.whose.map(|spot| (Use::In, "whose", spot.first(Self::whose_bytes(self.chats)))),
            self.positions.map(|spot| (Use::In, "positions", spot.first(Self::positions_bytes(self.rows)))),
            Some((Use::In, "places", self.places.first(Self::places_bytes(self.rows)))),
            Some((Use::In, "table", self.table.first(Self::table_bytes(self.tables, self.pages)))),
            Some((Use::In, "family", self.family.first(Self::family_bytes(self.rows)))),
            self.angles.map(|spot| (Use::In, "angles", spot.first(Self::angles_bytes(self.reach)))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads)))),
            Some((Use::In, "k", self.k.first(Self::k_bytes(self.rows)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.rows)))),
            Some((Use::InOut, "q", self.q.first(Self::q_bytes(self.rows, self.heads)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.slots)))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows, self.heads)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads)))),
            self.soon_codes.map(|spot| (Use::In, "soon_codes", spot.first(Self::soon_codes_bytes(self.soon_width)))),
            self.soon_scales.map(|spot| (Use::In, "soon_scales", spot.first(Self::soon_scales_bytes(self.soon_width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawAttend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawAttend {
            rows: self.rows,
            chats: self.chats,
            tables: self.tables,
            heads: self.heads,
            slots: self.slots,
            pages: self.pages,
            reach: self.reach,
            eps: self.eps,
            scale: self.scale,
            starts: self.starts.map_or(Ok(0), |spot| ground.address(spot))?,
            length: ground.address(self.length)?,
            whose: self.whose.map_or(Ok(0), |spot| ground.address(spot))?,
            positions: self.positions.map_or(Ok(0), |spot| ground.address(spot))?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            family: ground.address(self.family)?,
            angles: self.angles.map_or(Ok(0), |spot| ground.address(spot))?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            q: ground.address(self.q)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
            soon_width: self.soon_width,
            soon_codes: self.soon_codes.map_or(Ok(0), |spot| ground.address(spot))?,
            soon_scales: self.soon_scales.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.attend)(&raw, queue) }, of.why)
    }
}

/// Sum in rank order in float, round to half once
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sum {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 1..=4096
    pub rows: i32,
    /// 8..=32768. multiple of 8
    pub width: i32,
    /// read and written: half [rows][width], at a multiple of 16
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawSum {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    width: i32,
    hidden: u64,
}
const _: () = assert!(size_of::<RawSum>() == 64 && std::mem::offset_of!(RawSum, hidden) == 56);

impl Sum {
    pub const NAME: &'static str = "links_sum";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 8..=32768)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows, self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows, self.width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSum> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSum {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sum)(&raw, queue) }, of.why)
    }
}

/// Sum only the rows of this rank in rank order, rounding to half once
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SumRows {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 2..=4096. multiple of cards
    pub rows: i32,
    /// 8..=32768. multiple of 8
    pub width: i32,
    /// read and written: half [rows][width], at a multiple of 16
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawSumRows {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    width: i32,
    hidden: u64,
}
const _: () = assert!(size_of::<RawSumRows>() == 64 && std::mem::offset_of!(RawSumRows, hidden) == 56);

impl SumRows {
    pub const NAME: &'static str = "links_sum_rows";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 2..=4096)?;
        range("width", &[self.width], 8..=32768)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows, self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows, self.width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSumRows> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSumRows {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sum_rows)(&raw, queue) }, of.why)
    }
}

/// Publish the posted quarters and add this rank's rows in rank order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SumPosted {
    /// 8..=4092. true count, last quarter can be short or empty
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box3: Spot,
    /// read and written: half [up(rows, 4) / 4][5120], at a multiple of 16
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawSumPosted {
    rows: i32,
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    hidden: u64,
}
const _: () = assert!(size_of::<RawSumPosted>() == 56 && std::mem::offset_of!(RawSumPosted, hidden) == 48);

impl SumPosted {
    pub const NAME: &'static str = "links_sum_posted";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 8..=4092)?;
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.stride), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.stride), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.stride), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.stride))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.stride))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.stride))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.stride))),
            (Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSumPosted> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSumPosted {
            rows: self.rows,
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sum_posted)(&raw, queue) }, of.why)
    }
}

/// O or down over all cards; post norm, add to past, next norm
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sandwich {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096. rows a mail has room for
    pub most: i32,
    /// read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=512. not more than most
    pub rows: i32,
    /// 512..=32768. of this card's share, a multiple of 128
    pub width: i32,
    /// 6656..=6656
    pub columns: i32,
    pub factor: f32,
    /// read: u4 [columns][width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [columns][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: u8 [columns], at a multiple of 16; may be missing. as in multiply's plain
    pub bases: Option<Spot>,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    pub post_eps: f32,
    pub next_eps: f32,
    pub next_gemma: bool,
    /// written: half [rows][columns], at a multiple of 16
    pub hidden: Spot,
    /// read and written: half [rows][columns], at a multiple of 16
    pub past: Spot,
    /// read: half [columns], at a multiple of 16
    pub post: Spot,
    /// read: half [columns], at a multiple of 16
    pub next: Spot,
    /// 0..=2
    pub what: i32,
    /// 0..=79872. of the whole matrix behind
    pub next_columns: i32,
    /// 0..=39936. of Q and of the gate, or of what gate and up give
    pub more_columns: i32,
    /// 0..=1024
    pub kv_columns: i32,
    /// 0..=8
    pub parts: i32,
    pub next_scale: [f32; 4],
    /// read: u4 [next_columns][columns], at a multiple of 16; may be missing
    pub next_codes: Option<Spot>,
    /// read: u8 [next_columns][columns / 16], at a multiple of 16; may be missing
    pub next_scales: Option<Spot>,
    /// read: u8 [next_columns], at a multiple of 16; may be missing
    pub next_bases: Option<Spot>,
    /// written: half [rows][more_columns], at a multiple of 16; may be missing
    pub q: Option<Spot>,
    /// written: half [rows][more_columns], at a multiple of 16; may be missing
    pub gate: Option<Spot>,
    /// written: half [rows][kv_columns], at a multiple of 16; may be missing
    pub k: Option<Spot>,
    /// written: half [rows][kv_columns], at a multiple of 16; may be missing
    pub v: Option<Spot>,
    /// 0..=32768
    pub soon_width: i32,
    /// read: u4 [6656][soon_width], at a multiple of 16; may be missing
    pub soon_codes: Option<Spot>,
    /// read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing
    pub soon_scales: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSandwich {
    rank: i32,
    cards: i32,
    most: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    width: i32,
    columns: i32,
    factor: f32,
    codes: u64,
    scales: u64,
    bases: u64,
    input: u64,
    post_eps: f32,
    next_eps: f32,
    next_gemma: i32,
    hidden: u64,
    past: u64,
    post: u64,
    next: u64,
    what: i32,
    next_columns: i32,
    more_columns: i32,
    kv_columns: i32,
    parts: i32,
    next_scale: [f32; 4],
    next_codes: u64,
    next_scales: u64,
    next_bases: u64,
    q: u64,
    gate: u64,
    k: u64,
    v: u64,
    soon_width: i32,
    soon_codes: u64,
    soon_scales: u64,
}
const _: () = assert!(size_of::<RawSandwich>() == 272 && std::mem::offset_of!(RawSandwich, soon_scales) == 264);

impl Sandwich {
    pub const NAME: &'static str = "links_sandwich";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[whole(columns), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(16))])
    }

    /// So many bytes `bases` has; none if the numbers make no size.
    pub fn bases_bytes(columns: i32) -> Option<u64> {
        bytes(8, &[whole(columns)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns)])
    }

    /// So many bytes `next_codes` has; none if the numbers make no size.
    pub fn next_codes_bytes(next_columns: i32, columns: i32) -> Option<u64> {
        bytes(4, &[whole(next_columns), whole(columns)])
    }

    /// So many bytes `next_scales` has; none if the numbers make no size.
    pub fn next_scales_bytes(next_columns: i32, columns: i32) -> Option<u64> {
        bytes(8, &[whole(next_columns), over(whole(columns), whole(16))])
    }

    /// So many bytes `next_bases` has; none if the numbers make no size.
    pub fn next_bases_bytes(next_columns: i32) -> Option<u64> {
        bytes(8, &[whole(next_columns)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, more_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(more_columns)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, more_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(more_columns)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// So many bytes `soon_codes` has; none if the numbers make no size.
    pub fn soon_codes_bytes(soon_width: i32) -> Option<u64> {
        bytes(4, &[whole(6656), whole(soon_width)])
    }

    /// So many bytes `soon_scales` has; none if the numbers make no size.
    pub fn soon_scales_bytes(soon_width: i32) -> Option<u64> {
        bytes(8, &[whole(6656), over(whole(soon_width), whole(16))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=4096)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=512)?;
        range("width", &[self.width], 512..=32768)?;
        range("columns", &[self.columns], 6656..=6656)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.width), 16)?;
        self.bases.map_or(Ok(()), |spot| spot.takes("bases", Self::bases_bytes(self.columns), 16))?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows, self.columns), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows, self.columns), 16)?;
        self.post.takes("post", Self::post_bytes(self.columns), 16)?;
        self.next.takes("next", Self::next_bytes(self.columns), 16)?;
        range("what", &[self.what], 0..=2)?;
        range("next_columns", &[self.next_columns], 0..=79872)?;
        range("more_columns", &[self.more_columns], 0..=39936)?;
        range("kv_columns", &[self.kv_columns], 0..=1024)?;
        range("parts", &[self.parts], 0..=8)?;
        self.next_codes.map_or(Ok(()), |spot| spot.takes("next_codes", Self::next_codes_bytes(self.next_columns, self.columns), 16))?;
        self.next_scales.map_or(Ok(()), |spot| spot.takes("next_scales", Self::next_scales_bytes(self.next_columns, self.columns), 16))?;
        self.next_bases.map_or(Ok(()), |spot| spot.takes("next_bases", Self::next_bases_bytes(self.next_columns), 16))?;
        self.q.map_or(Ok(()), |spot| spot.takes("q", Self::q_bytes(self.rows, self.more_columns), 16))?;
        self.gate.map_or(Ok(()), |spot| spot.takes("gate", Self::gate_bytes(self.rows, self.more_columns), 16))?;
        self.k.map_or(Ok(()), |spot| spot.takes("k", Self::k_bytes(self.rows, self.kv_columns), 16))?;
        self.v.map_or(Ok(()), |spot| spot.takes("v", Self::v_bytes(self.rows, self.kv_columns), 16))?;
        range("soon_width", &[self.soon_width], 0..=32768)?;
        self.soon_codes.map_or(Ok(()), |spot| spot.takes("soon_codes", Self::soon_codes_bytes(self.soon_width), 16))?;
        self.soon_scales.map_or(Ok(()), |spot| spot.takes("soon_scales", Self::soon_scales_bytes(self.soon_width), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width)))),
            Some((Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.width)))),
            self.bases.map(|spot| (Use::In, "bases", spot.first(Self::bases_bytes(self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows, self.columns)))),
            Some((Use::InOut, "past", self.past.first(Self::past_bytes(self.rows, self.columns)))),
            Some((Use::In, "post", self.post.first(Self::post_bytes(self.columns)))),
            Some((Use::In, "next", self.next.first(Self::next_bytes(self.columns)))),
            self.next_codes.map(|spot| (Use::In, "next_codes", spot.first(Self::next_codes_bytes(self.next_columns, self.columns)))),
            self.next_scales.map(|spot| (Use::In, "next_scales", spot.first(Self::next_scales_bytes(self.next_columns, self.columns)))),
            self.next_bases.map(|spot| (Use::In, "next_bases", spot.first(Self::next_bases_bytes(self.next_columns)))),
            self.q.map(|spot| (Use::Out, "q", spot.first(Self::q_bytes(self.rows, self.more_columns)))),
            self.gate.map(|spot| (Use::Out, "gate", spot.first(Self::gate_bytes(self.rows, self.more_columns)))),
            self.k.map(|spot| (Use::Out, "k", spot.first(Self::k_bytes(self.rows, self.kv_columns)))),
            self.v.map(|spot| (Use::Out, "v", spot.first(Self::v_bytes(self.rows, self.kv_columns)))),
            self.soon_codes.map(|spot| (Use::In, "soon_codes", spot.first(Self::soon_codes_bytes(self.soon_width)))),
            self.soon_scales.map(|spot| (Use::In, "soon_scales", spot.first(Self::soon_scales_bytes(self.soon_width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSandwich> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSandwich {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            factor: self.factor,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            bases: self.bases.map_or(Ok(0), |spot| ground.address(spot))?,
            input: ground.address(self.input)?,
            post_eps: self.post_eps,
            next_eps: self.next_eps,
            next_gemma: i32::from(self.next_gemma),
            hidden: ground.address(self.hidden)?,
            past: ground.address(self.past)?,
            post: ground.address(self.post)?,
            next: ground.address(self.next)?,
            what: self.what,
            next_columns: self.next_columns,
            more_columns: self.more_columns,
            kv_columns: self.kv_columns,
            parts: self.parts,
            next_scale: self.next_scale,
            next_codes: self.next_codes.map_or(Ok(0), |spot| ground.address(spot))?,
            next_scales: self.next_scales.map_or(Ok(0), |spot| ground.address(spot))?,
            next_bases: self.next_bases.map_or(Ok(0), |spot| ground.address(spot))?,
            q: self.q.map_or(Ok(0), |spot| ground.address(spot))?,
            gate: self.gate.map_or(Ok(0), |spot| ground.address(spot))?,
            k: self.k.map_or(Ok(0), |spot| ground.address(spot))?,
            v: self.v.map_or(Ok(0), |spot| ground.address(spot))?,
            soon_width: self.soon_width,
            soon_codes: self.soon_codes.map_or(Ok(0), |spot| ground.address(spot))?,
            soon_scales: self.soon_scales.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sandwich)(&raw, queue) }, of.why)
    }
}

/// A matrix over all cards, by its width, and an RMS norm if there is a weight for it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finish {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096. rows a mail has room for
    pub most: i32,
    /// read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=512. not more than most
    pub rows: i32,
    /// 512..=32768. of this card's share, a multiple of 128
    pub width: i32,
    /// 6656..=6656
    pub columns: i32,
    /// 1..=4. so many shares of the width lie here: this card's alone, or those of all cards
    pub shares: i32,
    pub factor: f32,
    /// read: u4 [columns][shares * width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [columns][(shares * width) / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][shares * width], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
    pub eps: f32,
    /// read: half [columns], at a multiple of 16; may be missing
    pub weight: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawFinish {
    rank: i32,
    cards: i32,
    most: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    width: i32,
    columns: i32,
    shares: i32,
    factor: f32,
    codes: u64,
    scales: u64,
    input: u64,
    output: u64,
    eps: f32,
    weight: u64,
}
const _: () = assert!(size_of::<RawFinish>() == 128 && std::mem::offset_of!(RawFinish, weight) == 120);

impl Finish {
    pub const NAME: &'static str = "links_finish";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, shares: i32, width: i32) -> Option<u64> {
        bytes(4, &[whole(columns), times(whole(shares), whole(width))])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, shares: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(times(whole(shares), whole(width)), whole(16))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, shares: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), times(whole(shares), whole(width))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=4096)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=512)?;
        range("width", &[self.width], 512..=32768)?;
        range("columns", &[self.columns], 6656..=6656)?;
        range("shares", &[self.shares], 1..=4)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.shares, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.shares, self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.shares, self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        self.weight.map_or(Ok(()), |spot| spot.takes("weight", Self::weight_bytes(self.columns), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.shares, self.width)))),
            Some((Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.shares, self.width)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.shares, self.width)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns)))),
            self.weight.map(|spot| (Use::In, "weight", spot.first(Self::weight_bytes(self.columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFinish> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFinish {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            shares: self.shares,
            factor: self.factor,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
            eps: self.eps,
            weight: self.weight.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.finish)(&raw, queue) }, of.why)
    }
}

/// What the drafter keeps of up to 16 rows: the five taps' matrix over all cards, a norm, then K and V of its five layers into their slots
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keep {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096. rows a mail has room for
    pub most: i32,
    /// read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=16
    pub rows: i32,
    /// 512..=32768. of this card's share of the taps' matrix, which lies whole on every card
    pub width: i32,
    /// 6656..=6656
    pub columns: i32,
    pub factor: f32,
    /// read: u4 [columns][cards * width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [columns][(cards * width) / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][cards * width], at a multiple of 16
    pub input: Spot,
    pub eps: f32,
    /// read: half [columns], at a multiple of 16
    pub weight: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub normed: Spot,
    /// 1..=8
    pub parts: i32,
    /// of K and V of the first layer, and so on
    pub factors: [f32; 10],
    /// read: u4 [2048 / cards][columns], at a multiple of 16
    pub codes0: Spot,
    /// read: u4 [2048 / cards][columns], at a multiple of 16
    pub codes1: Spot,
    /// read: u4 [2048 / cards][columns], at a multiple of 16
    pub codes2: Spot,
    /// read: u4 [2048 / cards][columns], at a multiple of 16
    pub codes3: Spot,
    /// read: u4 [2048 / cards][columns], at a multiple of 16
    pub codes4: Spot,
    /// read: u8 [2048 / cards][columns / 16], at a multiple of 16
    pub scales0: Spot,
    /// read: u8 [2048 / cards][columns / 16], at a multiple of 16
    pub scales1: Spot,
    /// read: u8 [2048 / cards][columns / 16], at a multiple of 16
    pub scales2: Spot,
    /// read: u8 [2048 / cards][columns / 16], at a multiple of 16
    pub scales3: Spot,
    /// read: u8 [2048 / cards][columns / 16], at a multiple of 16
    pub scales4: Spot,
    /// written: half [10][rows][1024 / cards], at a multiple of 16
    pub kv: Spot,
    /// 16..=134217728
    pub slots: i32,
    /// read: i32 [rows], at a multiple of 4; may be missing
    pub path: Option<Spot>,
    /// read: i32 [rows], at a multiple of 4. -1 is read only
    pub places: Spot,
    /// read: f32 [rows][128], at a multiple of 16
    pub angles: Spot,
    /// read: half [128], at a multiple of 16
    pub norm0: Spot,
    /// read: half [128], at a multiple of 16
    pub norm1: Spot,
    /// read: half [128], at a multiple of 16
    pub norm2: Spot,
    /// read: half [128], at a multiple of 16
    pub norm3: Spot,
    /// read: half [128], at a multiple of 16
    pub norm4: Spot,
    /// read and written: half [5][slots][8 / cards][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [5][slots][8 / cards][128], at a multiple of 16
    pub values: Spot,
}

#[repr(C)]
pub(crate) struct RawKeep {
    rank: i32,
    cards: i32,
    most: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    width: i32,
    columns: i32,
    factor: f32,
    codes: u64,
    scales: u64,
    input: u64,
    eps: f32,
    weight: u64,
    normed: u64,
    parts: i32,
    factors: [f32; 10],
    codes0: u64,
    codes1: u64,
    codes2: u64,
    codes3: u64,
    codes4: u64,
    scales0: u64,
    scales1: u64,
    scales2: u64,
    scales3: u64,
    scales4: u64,
    kv: u64,
    slots: i32,
    path: u64,
    places: u64,
    angles: u64,
    norm0: u64,
    norm1: u64,
    norm2: u64,
    norm3: u64,
    norm4: u64,
    keys: u64,
    values: u64,
}
const _: () = assert!(size_of::<RawKeep>() == 344 && std::mem::offset_of!(RawKeep, values) == 336);

impl Keep {
    pub const NAME: &'static str = "links_keep";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, cards: i32, width: i32) -> Option<u64> {
        bytes(4, &[whole(columns), times(whole(cards), whole(width))])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, cards: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(times(whole(cards), whole(width)), whole(16))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, cards: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), times(whole(cards), whole(width))])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns)])
    }

    /// So many bytes `normed` has; none if the numbers make no size.
    pub fn normed_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(4, &[over(whole(2048), whole(cards)), whole(columns)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(4, &[over(whole(2048), whole(cards)), whole(columns)])
    }

    /// So many bytes `codes2` has; none if the numbers make no size.
    pub fn codes2_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(4, &[over(whole(2048), whole(cards)), whole(columns)])
    }

    /// So many bytes `codes3` has; none if the numbers make no size.
    pub fn codes3_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(4, &[over(whole(2048), whole(cards)), whole(columns)])
    }

    /// So many bytes `codes4` has; none if the numbers make no size.
    pub fn codes4_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(4, &[over(whole(2048), whole(cards)), whole(columns)])
    }

    /// So many bytes `scales0` has; none if the numbers make no size.
    pub fn scales0_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[over(whole(2048), whole(cards)), over(whole(columns), whole(16))])
    }

    /// So many bytes `scales1` has; none if the numbers make no size.
    pub fn scales1_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[over(whole(2048), whole(cards)), over(whole(columns), whole(16))])
    }

    /// So many bytes `scales2` has; none if the numbers make no size.
    pub fn scales2_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[over(whole(2048), whole(cards)), over(whole(columns), whole(16))])
    }

    /// So many bytes `scales3` has; none if the numbers make no size.
    pub fn scales3_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[over(whole(2048), whole(cards)), over(whole(columns), whole(16))])
    }

    /// So many bytes `scales4` has; none if the numbers make no size.
    pub fn scales4_bytes(cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[over(whole(2048), whole(cards)), over(whole(columns), whole(16))])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(10), whole(rows), over(whole(1024), whole(cards))])
    }

    /// So many bytes `path` has; none if the numbers make no size.
    pub fn path_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(128)])
    }

    /// So many bytes `norm0` has; none if the numbers make no size.
    pub fn norm0_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `norm1` has; none if the numbers make no size.
    pub fn norm1_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `norm2` has; none if the numbers make no size.
    pub fn norm2_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `norm3` has; none if the numbers make no size.
    pub fn norm3_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `norm4` has; none if the numbers make no size.
    pub fn norm4_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(5), whole(slots), over(whole(8), whole(cards)), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(5), whole(slots), over(whole(8), whole(cards)), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=4096)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=16)?;
        range("width", &[self.width], 512..=32768)?;
        range("columns", &[self.columns], 6656..=6656)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.cards, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.cards, self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.cards, self.width), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.columns), 16)?;
        self.normed.takes("normed", Self::normed_bytes(self.rows, self.columns), 16)?;
        range("parts", &[self.parts], 1..=8)?;
        self.codes0.takes("codes0", Self::codes0_bytes(self.cards, self.columns), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(self.cards, self.columns), 16)?;
        self.codes2.takes("codes2", Self::codes2_bytes(self.cards, self.columns), 16)?;
        self.codes3.takes("codes3", Self::codes3_bytes(self.cards, self.columns), 16)?;
        self.codes4.takes("codes4", Self::codes4_bytes(self.cards, self.columns), 16)?;
        self.scales0.takes("scales0", Self::scales0_bytes(self.cards, self.columns), 16)?;
        self.scales1.takes("scales1", Self::scales1_bytes(self.cards, self.columns), 16)?;
        self.scales2.takes("scales2", Self::scales2_bytes(self.cards, self.columns), 16)?;
        self.scales3.takes("scales3", Self::scales3_bytes(self.cards, self.columns), 16)?;
        self.scales4.takes("scales4", Self::scales4_bytes(self.cards, self.columns), 16)?;
        self.kv.takes("kv", Self::kv_bytes(self.rows, self.cards), 16)?;
        range("slots", &[self.slots], 16..=134217728)?;
        self.path.map_or(Ok(()), |spot| spot.takes("path", Self::path_bytes(self.rows), 4))?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 16)?;
        self.norm0.takes("norm0", Self::norm0_bytes(), 16)?;
        self.norm1.takes("norm1", Self::norm1_bytes(), 16)?;
        self.norm2.takes("norm2", Self::norm2_bytes(), 16)?;
        self.norm3.takes("norm3", Self::norm3_bytes(), 16)?;
        self.norm4.takes("norm4", Self::norm4_bytes(), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.cards), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.cards, self.width)))),
            Some((Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.cards, self.width)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.cards, self.width)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes(self.columns)))),
            Some((Use::Out, "normed", self.normed.first(Self::normed_bytes(self.rows, self.columns)))),
            Some((Use::In, "codes0", self.codes0.first(Self::codes0_bytes(self.cards, self.columns)))),
            Some((Use::In, "codes1", self.codes1.first(Self::codes1_bytes(self.cards, self.columns)))),
            Some((Use::In, "codes2", self.codes2.first(Self::codes2_bytes(self.cards, self.columns)))),
            Some((Use::In, "codes3", self.codes3.first(Self::codes3_bytes(self.cards, self.columns)))),
            Some((Use::In, "codes4", self.codes4.first(Self::codes4_bytes(self.cards, self.columns)))),
            Some((Use::In, "scales0", self.scales0.first(Self::scales0_bytes(self.cards, self.columns)))),
            Some((Use::In, "scales1", self.scales1.first(Self::scales1_bytes(self.cards, self.columns)))),
            Some((Use::In, "scales2", self.scales2.first(Self::scales2_bytes(self.cards, self.columns)))),
            Some((Use::In, "scales3", self.scales3.first(Self::scales3_bytes(self.cards, self.columns)))),
            Some((Use::In, "scales4", self.scales4.first(Self::scales4_bytes(self.cards, self.columns)))),
            Some((Use::Out, "kv", self.kv.first(Self::kv_bytes(self.rows, self.cards)))),
            self.path.map(|spot| (Use::In, "path", spot.first(Self::path_bytes(self.rows)))),
            Some((Use::In, "places", self.places.first(Self::places_bytes(self.rows)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::In, "norm0", self.norm0.first(Self::norm0_bytes()))),
            Some((Use::In, "norm1", self.norm1.first(Self::norm1_bytes()))),
            Some((Use::In, "norm2", self.norm2.first(Self::norm2_bytes()))),
            Some((Use::In, "norm3", self.norm3.first(Self::norm3_bytes()))),
            Some((Use::In, "norm4", self.norm4.first(Self::norm4_bytes()))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.cards)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.cards)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawKeep> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawKeep {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            factor: self.factor,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            input: ground.address(self.input)?,
            eps: self.eps,
            weight: ground.address(self.weight)?,
            normed: ground.address(self.normed)?,
            parts: self.parts,
            factors: self.factors,
            codes0: ground.address(self.codes0)?,
            codes1: ground.address(self.codes1)?,
            codes2: ground.address(self.codes2)?,
            codes3: ground.address(self.codes3)?,
            codes4: ground.address(self.codes4)?,
            scales0: ground.address(self.scales0)?,
            scales1: ground.address(self.scales1)?,
            scales2: ground.address(self.scales2)?,
            scales3: ground.address(self.scales3)?,
            scales4: ground.address(self.scales4)?,
            kv: ground.address(self.kv)?,
            slots: self.slots,
            path: self.path.map_or(Ok(0), |spot| ground.address(spot))?,
            places: ground.address(self.places)?,
            angles: ground.address(self.angles)?,
            norm0: ground.address(self.norm0)?,
            norm1: ground.address(self.norm1)?,
            norm2: ground.address(self.norm2)?,
            norm3: ground.address(self.norm3)?,
            norm4: ground.address(self.norm4)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.keep)(&raw, queue) }, of.why)
    }
}

/// The filter's matrix over all cards, its first side, then the matrix that gets that
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inlet {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096. rows a mail has room for
    pub most: i32,
    /// read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=16
    pub chats: i32,
    /// 2..=16. rows of a chat; all rows together not more than most
    pub block: i32,
    /// 1664..=1664
    pub columns: i32,
    pub scale: f32,
    /// read: half [chats * block][6656], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][6656], at a multiple of 16
    pub weight: Spot,
    /// read: half [2][2][6656], at a multiple of 16
    pub base: Spot,
    /// written: half [chats * block][columns], at a multiple of 16
    pub delta: Spot,
    /// written: half [chats * block][6656], at a multiple of 16
    pub output: Spot,
    /// 0..=3
    pub what: i32,
    /// 0..=79872. of the whole matrix behind
    pub next_columns: i32,
    /// 0..=39936. of Q and of the gate, or of what gate and up give
    pub more_columns: i32,
    /// 0..=1024
    pub kv_columns: i32,
    /// 0..=8
    pub parts: i32,
    pub next_scale: [f32; 4],
    /// read: u4 [next_columns][6656], at a multiple of 16; may be missing
    pub next_codes: Option<Spot>,
    /// read: u8 [next_columns][6656 / 16], at a multiple of 16; may be missing
    pub next_scales: Option<Spot>,
    /// read: u8 [next_columns], at a multiple of 16; may be missing
    pub next_bases: Option<Spot>,
    /// written: half [chats * block][more_columns], at a multiple of 16; may be missing
    pub q: Option<Spot>,
    /// written: half [chats * block][more_columns], at a multiple of 16; may be missing
    pub gate: Option<Spot>,
    /// written: half [chats * block][kv_columns], at a multiple of 16; may be missing
    pub k: Option<Spot>,
    /// written: half [chats * block][kv_columns], at a multiple of 16; may be missing
    pub v: Option<Spot>,
    /// 0..=32768
    pub soon_width: i32,
    /// read: u4 [6656][soon_width], at a multiple of 16; may be missing
    pub soon_codes: Option<Spot>,
    /// read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing
    pub soon_scales: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawInlet {
    rank: i32,
    cards: i32,
    most: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    chats: i32,
    block: i32,
    columns: i32,
    scale: f32,
    input: u64,
    weight: u64,
    base: u64,
    delta: u64,
    output: u64,
    what: i32,
    next_columns: i32,
    more_columns: i32,
    kv_columns: i32,
    parts: i32,
    next_scale: [f32; 4],
    next_codes: u64,
    next_scales: u64,
    next_bases: u64,
    q: u64,
    gate: u64,
    k: u64,
    v: u64,
    soon_width: i32,
    soon_codes: u64,
    soon_scales: u64,
}
const _: () = assert!(size_of::<RawInlet>() == 232 && std::mem::offset_of!(RawInlet, soon_scales) == 224);

impl Inlet {
    pub const NAME: &'static str = "links_inlet";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(6656)])
    }

    /// So many bytes `base` has; none if the numbers make no size.
    pub fn base_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(2), whole(6656)])
    }

    /// So many bytes `delta` has; none if the numbers make no size.
    pub fn delta_bytes(chats: i32, block: i32, columns: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// So many bytes `next_codes` has; none if the numbers make no size.
    pub fn next_codes_bytes(next_columns: i32) -> Option<u64> {
        bytes(4, &[whole(next_columns), whole(6656)])
    }

    /// So many bytes `next_scales` has; none if the numbers make no size.
    pub fn next_scales_bytes(next_columns: i32) -> Option<u64> {
        bytes(8, &[whole(next_columns), over(whole(6656), whole(16))])
    }

    /// So many bytes `next_bases` has; none if the numbers make no size.
    pub fn next_bases_bytes(next_columns: i32) -> Option<u64> {
        bytes(8, &[whole(next_columns)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(chats: i32, block: i32, more_columns: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(more_columns)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(chats: i32, block: i32, more_columns: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(more_columns)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(chats: i32, block: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(kv_columns)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(chats: i32, block: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(kv_columns)])
    }

    /// So many bytes `soon_codes` has; none if the numbers make no size.
    pub fn soon_codes_bytes(soon_width: i32) -> Option<u64> {
        bytes(4, &[whole(6656), whole(soon_width)])
    }

    /// So many bytes `soon_scales` has; none if the numbers make no size.
    pub fn soon_scales_bytes(soon_width: i32) -> Option<u64> {
        bytes(8, &[whole(6656), over(whole(soon_width), whole(16))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=4096)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        range("columns", &[self.columns], 1664..=1664)?;
        self.input.takes("input", Self::input_bytes(self.chats, self.block), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.columns), 16)?;
        self.base.takes("base", Self::base_bytes(), 16)?;
        self.delta.takes("delta", Self::delta_bytes(self.chats, self.block, self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.chats, self.block), 16)?;
        range("what", &[self.what], 0..=3)?;
        range("next_columns", &[self.next_columns], 0..=79872)?;
        range("more_columns", &[self.more_columns], 0..=39936)?;
        range("kv_columns", &[self.kv_columns], 0..=1024)?;
        range("parts", &[self.parts], 0..=8)?;
        self.next_codes.map_or(Ok(()), |spot| spot.takes("next_codes", Self::next_codes_bytes(self.next_columns), 16))?;
        self.next_scales.map_or(Ok(()), |spot| spot.takes("next_scales", Self::next_scales_bytes(self.next_columns), 16))?;
        self.next_bases.map_or(Ok(()), |spot| spot.takes("next_bases", Self::next_bases_bytes(self.next_columns), 16))?;
        self.q.map_or(Ok(()), |spot| spot.takes("q", Self::q_bytes(self.chats, self.block, self.more_columns), 16))?;
        self.gate.map_or(Ok(()), |spot| spot.takes("gate", Self::gate_bytes(self.chats, self.block, self.more_columns), 16))?;
        self.k.map_or(Ok(()), |spot| spot.takes("k", Self::k_bytes(self.chats, self.block, self.kv_columns), 16))?;
        self.v.map_or(Ok(()), |spot| spot.takes("v", Self::v_bytes(self.chats, self.block, self.kv_columns), 16))?;
        range("soon_width", &[self.soon_width], 0..=32768)?;
        self.soon_codes.map_or(Ok(()), |spot| spot.takes("soon_codes", Self::soon_codes_bytes(self.soon_width), 16))?;
        self.soon_scales.map_or(Ok(()), |spot| spot.takes("soon_scales", Self::soon_scales_bytes(self.soon_width), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.chats, self.block)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes(self.columns)))),
            Some((Use::In, "base", self.base.first(Self::base_bytes()))),
            Some((Use::Out, "delta", self.delta.first(Self::delta_bytes(self.chats, self.block, self.columns)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.chats, self.block)))),
            self.next_codes.map(|spot| (Use::In, "next_codes", spot.first(Self::next_codes_bytes(self.next_columns)))),
            self.next_scales.map(|spot| (Use::In, "next_scales", spot.first(Self::next_scales_bytes(self.next_columns)))),
            self.next_bases.map(|spot| (Use::In, "next_bases", spot.first(Self::next_bases_bytes(self.next_columns)))),
            self.q.map(|spot| (Use::Out, "q", spot.first(Self::q_bytes(self.chats, self.block, self.more_columns)))),
            self.gate.map(|spot| (Use::Out, "gate", spot.first(Self::gate_bytes(self.chats, self.block, self.more_columns)))),
            self.k.map(|spot| (Use::Out, "k", spot.first(Self::k_bytes(self.chats, self.block, self.kv_columns)))),
            self.v.map(|spot| (Use::Out, "v", spot.first(Self::v_bytes(self.chats, self.block, self.kv_columns)))),
            self.soon_codes.map(|spot| (Use::In, "soon_codes", spot.first(Self::soon_codes_bytes(self.soon_width)))),
            self.soon_scales.map(|spot| (Use::In, "soon_scales", spot.first(Self::soon_scales_bytes(self.soon_width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInlet> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInlet {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            chats: self.chats,
            block: self.block,
            columns: self.columns,
            scale: self.scale,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            base: ground.address(self.base)?,
            delta: ground.address(self.delta)?,
            output: ground.address(self.output)?,
            what: self.what,
            next_columns: self.next_columns,
            more_columns: self.more_columns,
            kv_columns: self.kv_columns,
            parts: self.parts,
            next_scale: self.next_scale,
            next_codes: self.next_codes.map_or(Ok(0), |spot| ground.address(spot))?,
            next_scales: self.next_scales.map_or(Ok(0), |spot| ground.address(spot))?,
            next_bases: self.next_bases.map_or(Ok(0), |spot| ground.address(spot))?,
            q: self.q.map_or(Ok(0), |spot| ground.address(spot))?,
            gate: self.gate.map_or(Ok(0), |spot| ground.address(spot))?,
            k: self.k.map_or(Ok(0), |spot| ground.address(spot))?,
            v: self.v.map_or(Ok(0), |spot| ground.address(spot))?,
            soon_width: self.soon_width,
            soon_codes: self.soon_codes.map_or(Ok(0), |spot| ground.address(spot))?,
            soon_scales: self.soon_scales.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.inlet)(&raw, queue) }, of.why)
    }
}

/// O or down of the drafter over all cards, the filter's second side, the residual and a norm
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outlet {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096. rows a mail has room for
    pub most: i32,
    /// read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=16
    pub chats: i32,
    /// 2..=16. rows of a chat; all rows together not more than most
    pub block: i32,
    /// 512..=32768. of this card's share, a multiple of 128
    pub width: i32,
    /// 6656..=6656
    pub columns: i32,
    pub factor: f32,
    /// read: u4 [columns][width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [columns][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: u8 [columns], at a multiple of 16; may be missing
    pub bases: Option<Spot>,
    /// read: half [chats * block][width], at a multiple of 16
    pub input: Spot,
    /// read: half [chats * block][1664], at a multiple of 16
    pub delta: Spot,
    /// read: half [2][2][6656], at a multiple of 16
    pub base: Spot,
    /// read and written: f32 [chats * block][6656], at a multiple of 4
    pub past: Spot,
    /// read: half [6656], at a multiple of 16
    pub weight: Spot,
    /// written: half [chats * block][6656], at a multiple of 16
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawOutlet {
    rank: i32,
    cards: i32,
    most: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    chats: i32,
    block: i32,
    width: i32,
    columns: i32,
    factor: f32,
    codes: u64,
    scales: u64,
    bases: u64,
    input: u64,
    delta: u64,
    base: u64,
    past: u64,
    weight: u64,
    hidden: u64,
}
const _: () = assert!(size_of::<RawOutlet>() == 152 && std::mem::offset_of!(RawOutlet, hidden) == 144);

impl Outlet {
    pub const NAME: &'static str = "links_outlet";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[whole(columns), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(16))])
    }

    /// So many bytes `bases` has; none if the numbers make no size.
    pub fn bases_bytes(columns: i32) -> Option<u64> {
        bytes(8, &[whole(columns)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(chats: i32, block: i32, width: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(width)])
    }

    /// So many bytes `delta` has; none if the numbers make no size.
    pub fn delta_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(1664)])
    }

    /// So many bytes `base` has; none if the numbers make no size.
    pub fn base_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(2), whole(6656)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(6656)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=4096)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        range("width", &[self.width], 512..=32768)?;
        range("columns", &[self.columns], 6656..=6656)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.width), 16)?;
        self.bases.map_or(Ok(()), |spot| spot.takes("bases", Self::bases_bytes(self.columns), 16))?;
        self.input.takes("input", Self::input_bytes(self.chats, self.block, self.width), 16)?;
        self.delta.takes("delta", Self::delta_bytes(self.chats, self.block), 16)?;
        self.base.takes("base", Self::base_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.chats, self.block), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.chats, self.block), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width)))),
            Some((Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.width)))),
            self.bases.map(|spot| (Use::In, "bases", spot.first(Self::bases_bytes(self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.chats, self.block, self.width)))),
            Some((Use::In, "delta", self.delta.first(Self::delta_bytes(self.chats, self.block)))),
            Some((Use::In, "base", self.base.first(Self::base_bytes()))),
            Some((Use::InOut, "past", self.past.first(Self::past_bytes(self.chats, self.block)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.chats, self.block)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawOutlet> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawOutlet {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            chats: self.chats,
            block: self.block,
            width: self.width,
            columns: self.columns,
            factor: self.factor,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            bases: self.bases.map_or(Ok(0), |spot| ground.address(spot))?,
            input: ground.address(self.input)?,
            delta: ground.address(self.delta)?,
            base: ground.address(self.base)?,
            past: ground.address(self.past)?,
            weight: ground.address(self.weight)?,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.outlet)(&raw, queue) }, of.why)
    }
}

/// Exchange one score and global word number per row. Smallest ID wins ties. Invalid local choices give -1 everywhere
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Best {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 1..=160
    pub rows: i32,
    /// 8..=524288. padded shard width, multiple of 8
    pub columns: i32,
    /// 1..=524288. global, before padding
    pub words: i32,
    /// read: half [rows][columns], at a multiple of 16. capped
    pub scores: Spot,
    /// read: i32 [rows], at a multiple of 4. local column from head_capped
    pub local: Spot,
    /// written: i32 [rows], at a multiple of 4
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawBest {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    columns: i32,
    words: i32,
    scores: u64,
    local: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawBest>() == 88 && std::mem::offset_of!(RawBest, best) == 80);

impl Best {
    pub const NAME: &'static str = "links_best";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `local` has; none if the numbers make no size.
    pub fn local_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 8..=524288)?;
        range("words", &[self.words], 1..=524288)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.columns), 16)?;
        self.local.takes("local", Self::local_bytes(self.rows), 4)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows, self.columns)))),
            Some((Use::In, "local", self.local.first(Self::local_bytes(self.rows)))),
            Some((Use::Out, "best", self.best.first(Self::best_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBest> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBest {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            columns: self.columns,
            words: self.words,
            scores: ground.address(self.scores)?,
            local: ground.address(self.local)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.best)(&raw, queue) }, of.why)
    }
}

/// Join draw_tiles candidates by rank for draw_choose
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tiles {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 1..=160
    pub rows: i32,
    /// 1..=524288
    pub columns: i32,
    /// read: u64 [rows][up(columns, 4096) / 4096][64], at a multiple of 8
    pub input: Spot,
    /// written: u64 [cards][rows][up(columns, 4096) / 4096][64], at a multiple of 8
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawTiles {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    columns: i32,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawTiles>() == 72 && std::mem::offset_of!(RawTiles, output) == 64);

impl Tiles {
    pub const NAME: &'static str = "links_tiles";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(64, &[whole(rows), over(up(whole(columns), whole(4096)), whole(4096)), whole(64)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(cards: i32, rows: i32, columns: i32) -> Option<u64> {
        bytes(64, &[whole(cards), whole(rows), over(up(whole(columns), whole(4096)), whole(4096)), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 1..=524288)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.columns), 8)?;
        self.output.takes("output", Self::output_bytes(self.cards, self.rows, self.columns), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.columns)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.cards, self.rows, self.columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTiles> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTiles {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            columns: self.columns,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.tiles)(&raw, queue) }, of.why)
    }
}

/// Join the capped score shards by rank for draw_pick and draw_logprobs
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scores {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 1..=160
    pub rows: i32,
    /// 8..=524288. padded shard width, multiple of 8
    pub columns: i32,
    /// read: half [rows][columns], at a multiple of 16
    pub input: Spot,
    /// written: half [cards][rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawScores {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    columns: i32,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawScores>() == 72 && std::mem::offset_of!(RawScores, output) == 64);

impl Scores {
    pub const NAME: &'static str = "links_scores";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(cards: i32, rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 8..=524288)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.cards, self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.columns)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.cards, self.rows, self.columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawScores> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawScores {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            columns: self.columns,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.scores)(&raw, queue) }, of.why)
    }
}

/// Look up global IDs in a table of consecutive shards. Missing or padded IDs give zero
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Table {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 1..=4096
    pub rows: i32,
    /// 8..=32768. multiple of 8
    pub width: i32,
    /// 1..=16777216. padded rows on each card
    pub entries: i32,
    /// 1..=16777216. global, before padding
    pub words: i32,
    /// read: i32 [rows], at a multiple of 4. same on every card
    pub word: Spot,
    /// read: half [entries][width], at a multiple of 16
    pub shard: Spot,
    /// written: half [rows][width], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawTable {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    width: i32,
    entries: i32,
    words: i32,
    word: u64,
    shard: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawTable>() == 88 && std::mem::offset_of!(RawTable, output) == 80);

impl Table {
    pub const NAME: &'static str = "links_table";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `word` has; none if the numbers make no size.
    pub fn word_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `shard` has; none if the numbers make no size.
    pub fn shard_bytes(entries: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(entries), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 8..=32768)?;
        range("entries", &[self.entries], 1..=16777216)?;
        range("words", &[self.words], 1..=16777216)?;
        self.word.takes("word", Self::word_bytes(self.rows), 4)?;
        self.shard.takes("shard", Self::shard_bytes(self.entries, self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "word", self.word.first(Self::word_bytes(self.rows)))),
            Some((Use::In, "shard", self.shard.first(Self::shard_bytes(self.entries, self.width)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTable> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTable {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            entries: self.entries,
            words: self.words,
            word: ground.address(self.word)?,
            shard: ground.address(self.shard)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.table)(&raw, queue) }, of.why)
    }
}

/// Move accepted target keys and values, one local K and V head
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shift {
    /// 1..=64
    pub rows: i32,
    /// 1..=52
    pub layers: i32,
    /// 16..=134217728
    pub slots: i32,
    /// read: i32 [rows], at a multiple of 4
    pub source: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub to: Spot,
    /// read and written: half [2][layers][slots][128], at a multiple of 16
    pub pool: Spot,
}

#[repr(C)]
pub(crate) struct RawShift {
    rows: i32,
    layers: i32,
    slots: i32,
    source: u64,
    to: u64,
    pool: u64,
}
const _: () = assert!(size_of::<RawShift>() == 40 && std::mem::offset_of!(RawShift, pool) == 32);

impl Shift {
    pub const NAME: &'static str = "links_shift";

    /// So many bytes `source` has; none if the numbers make no size.
    pub fn source_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `to` has; none if the numbers make no size.
    pub fn to_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `pool` has; none if the numbers make no size.
    pub fn pool_bytes(layers: i32, slots: i32) -> Option<u64> {
        bytes(16, &[whole(2), whole(layers), whole(slots), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("layers", &[self.layers], 1..=52)?;
        range("slots", &[self.slots], 16..=134217728)?;
        self.source.takes("source", Self::source_bytes(self.rows), 4)?;
        self.to.takes("to", Self::to_bytes(self.rows), 4)?;
        self.pool.takes("pool", Self::pool_bytes(self.layers, self.slots), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "source", self.source.first(Self::source_bytes(self.rows))),
            (Use::In, "to", self.to.first(Self::to_bytes(self.rows))),
            (Use::InOut, "pool", self.pool.first(Self::pool_bytes(self.layers, self.slots))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawShift> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawShift {
            rows: self.rows,
            layers: self.layers,
            slots: self.slots,
            source: ground.address(self.source)?,
            to: ground.address(self.to)?,
            pool: ground.address(self.pool)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.shift)(&raw, queue) }, of.why)
    }
}

/// Keep a shard of draft context on the same window page numbers
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Remember {
    /// 2..=4
    pub cards: i32,
    /// 1..=8192
    pub rows: i32,
    /// 16..=134217728
    pub slots: i32,
    /// read: i32 [rows], at a multiple of 4; may be missing
    pub path: Option<Spot>,
    /// read: i32 [rows], at a multiple of 4. -1 is read only
    pub places: Spot,
    /// read: f32 [rows][128], at a multiple of 16. indexed by source row, including tree siblings
    pub angles: Spot,
    /// read: half [128], at a multiple of 16
    pub weight: Spot,
    /// read: half [rows][8 / cards][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][8 / cards][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [slots][8 / cards][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][8 / cards][128], at a multiple of 16
    pub values: Spot,
}

#[repr(C)]
pub(crate) struct RawRemember {
    cards: i32,
    rows: i32,
    slots: i32,
    path: u64,
    places: u64,
    angles: u64,
    weight: u64,
    k: u64,
    v: u64,
    keys: u64,
    values: u64,
}
const _: () = assert!(size_of::<RawRemember>() == 80 && std::mem::offset_of!(RawRemember, values) == 72);

impl Remember {
    pub const NAME: &'static str = "links_remember";

    /// So many bytes `path` has; none if the numbers make no size.
    pub fn path_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(128)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(8), whole(cards)), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(8), whole(cards)), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(slots), over(whole(8), whole(cards)), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(slots), over(whole(8), whole(cards)), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 1..=8192)?;
        range("slots", &[self.slots], 16..=134217728)?;
        self.path.map_or(Ok(()), |spot| spot.takes("path", Self::path_bytes(self.rows), 4))?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.cards), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.cards), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.cards), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.path.map(|spot| (Use::In, "path", spot.first(Self::path_bytes(self.rows)))),
            Some((Use::In, "places", self.places.first(Self::places_bytes(self.rows)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes()))),
            Some((Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.cards)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.cards)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.cards)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.cards)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRemember> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRemember {
            cards: self.cards,
            rows: self.rows,
            slots: self.slots,
            path: self.path.map_or(Ok(0), |spot| ground.address(spot))?,
            places: ground.address(self.places)?,
            angles: ground.address(self.angles)?,
            weight: ground.address(self.weight)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.remember)(&raw, queue) }, of.why)
    }
}

/// Attention over this rank's draft query heads and context
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// 2..=4
    pub cards: i32,
    /// 1..=16
    pub chats: i32,
    /// 2..=16
    pub block: i32,
    /// 16..=134217728
    pub slots: i32,
    /// 1..=8388608
    pub pages: i32,
    /// 1..=65
    pub tables: i32,
    /// read: i32 [chats][5], at a multiple of 4
    pub requests: Spot,
    /// read: i32 [chats], at a multiple of 4; may be missing
    pub extra: Option<Spot>,
    /// read: f32 [chats][block + 7][128], at a multiple of 16
    pub angles: Spot,
    /// read: i32 [tables][pages], at a multiple of 4
    pub table: Spot,
    /// read: half [slots][8 / cards][128], at a multiple of 16
    pub keys: Spot,
    /// read: half [slots][8 / cards][128], at a multiple of 16
    pub values: Spot,
    /// read: half [128], at a multiple of 16
    pub q_norm: Spot,
    /// read: half [128], at a multiple of 16
    pub k_norm: Spot,
    /// read and written: half [chats * block][32 / cards][128], at a multiple of 16
    pub q: Spot,
    /// read and written: half [chats * block][8 / cards][128], at a multiple of 16
    pub k: Spot,
    /// read: half [chats * block][8 / cards][128], at a multiple of 16
    pub v: Spot,
    /// work space: f32 [chats * block][32 / cards][32][130], at a multiple of 16
    pub sums: Spot,
    /// written: half [chats * block][32 / cards][128], at a multiple of 16
    pub output: Spot,
    /// 0..=32768
    pub soon_width: i32,
    /// read: u4 [6656][soon_width], at a multiple of 16; may be missing
    pub soon_codes: Option<Spot>,
    /// read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing
    pub soon_scales: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawLook {
    cards: i32,
    chats: i32,
    block: i32,
    slots: i32,
    pages: i32,
    tables: i32,
    requests: u64,
    extra: u64,
    angles: u64,
    table: u64,
    keys: u64,
    values: u64,
    q_norm: u64,
    k_norm: u64,
    q: u64,
    k: u64,
    v: u64,
    sums: u64,
    output: u64,
    soon_width: i32,
    soon_codes: u64,
    soon_scales: u64,
}
const _: () = assert!(size_of::<RawLook>() == 152 && std::mem::offset_of!(RawLook, soon_scales) == 144);

impl Look {
    pub const NAME: &'static str = "links_look";

    /// So many bytes `requests` has; none if the numbers make no size.
    pub fn requests_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(5)])
    }

    /// So many bytes `extra` has; none if the numbers make no size.
    pub fn extra_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(32, &[whole(chats), plus(whole(block), whole(7)), whole(128)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(tables: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(tables), whole(pages)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(slots), over(whole(8), whole(cards)), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(slots), over(whole(8), whole(cards)), whole(128)])
    }

    /// So many bytes `q_norm` has; none if the numbers make no size.
    pub fn q_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `k_norm` has; none if the numbers make no size.
    pub fn k_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(chats: i32, block: i32, cards: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), over(whole(32), whole(cards)), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(chats: i32, block: i32, cards: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), over(whole(8), whole(cards)), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(chats: i32, block: i32, cards: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), over(whole(8), whole(cards)), whole(128)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(chats: i32, block: i32, cards: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(block)), over(whole(32), whole(cards)), whole(32), whole(130)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(chats: i32, block: i32, cards: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), over(whole(32), whole(cards)), whole(128)])
    }

    /// So many bytes `soon_codes` has; none if the numbers make no size.
    pub fn soon_codes_bytes(soon_width: i32) -> Option<u64> {
        bytes(4, &[whole(6656), whole(soon_width)])
    }

    /// So many bytes `soon_scales` has; none if the numbers make no size.
    pub fn soon_scales_bytes(soon_width: i32) -> Option<u64> {
        bytes(8, &[whole(6656), over(whole(soon_width), whole(16))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("cards", &[self.cards], 2..=4)?;
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        range("slots", &[self.slots], 16..=134217728)?;
        range("pages", &[self.pages], 1..=8388608)?;
        range("tables", &[self.tables], 1..=65)?;
        self.requests.takes("requests", Self::requests_bytes(self.chats), 4)?;
        self.extra.map_or(Ok(()), |spot| spot.takes("extra", Self::extra_bytes(self.chats), 4))?;
        self.angles.takes("angles", Self::angles_bytes(self.chats, self.block), 16)?;
        self.table.takes("table", Self::table_bytes(self.tables, self.pages), 4)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.cards), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.cards), 16)?;
        self.q_norm.takes("q_norm", Self::q_norm_bytes(), 16)?;
        self.k_norm.takes("k_norm", Self::k_norm_bytes(), 16)?;
        self.q.takes("q", Self::q_bytes(self.chats, self.block, self.cards), 16)?;
        self.k.takes("k", Self::k_bytes(self.chats, self.block, self.cards), 16)?;
        self.v.takes("v", Self::v_bytes(self.chats, self.block, self.cards), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.chats, self.block, self.cards), 16)?;
        self.output.takes("output", Self::output_bytes(self.chats, self.block, self.cards), 16)?;
        range("soon_width", &[self.soon_width], 0..=32768)?;
        self.soon_codes.map_or(Ok(()), |spot| spot.takes("soon_codes", Self::soon_codes_bytes(self.soon_width), 16))?;
        self.soon_scales.map_or(Ok(()), |spot| spot.takes("soon_scales", Self::soon_scales_bytes(self.soon_width), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "requests", self.requests.first(Self::requests_bytes(self.chats)))),
            self.extra.map(|spot| (Use::In, "extra", spot.first(Self::extra_bytes(self.chats)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.chats, self.block)))),
            Some((Use::In, "table", self.table.first(Self::table_bytes(self.tables, self.pages)))),
            Some((Use::In, "keys", self.keys.first(Self::keys_bytes(self.slots, self.cards)))),
            Some((Use::In, "values", self.values.first(Self::values_bytes(self.slots, self.cards)))),
            Some((Use::In, "q_norm", self.q_norm.first(Self::q_norm_bytes()))),
            Some((Use::In, "k_norm", self.k_norm.first(Self::k_norm_bytes()))),
            Some((Use::InOut, "q", self.q.first(Self::q_bytes(self.chats, self.block, self.cards)))),
            Some((Use::InOut, "k", self.k.first(Self::k_bytes(self.chats, self.block, self.cards)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.chats, self.block, self.cards)))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.chats, self.block, self.cards)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.chats, self.block, self.cards)))),
            self.soon_codes.map(|spot| (Use::In, "soon_codes", spot.first(Self::soon_codes_bytes(self.soon_width)))),
            self.soon_scales.map(|spot| (Use::In, "soon_scales", spot.first(Self::soon_scales_bytes(self.soon_width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLook> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLook {
            cards: self.cards,
            chats: self.chats,
            block: self.block,
            slots: self.slots,
            pages: self.pages,
            tables: self.tables,
            requests: ground.address(self.requests)?,
            extra: self.extra.map_or(Ok(0), |spot| ground.address(spot))?,
            angles: ground.address(self.angles)?,
            table: ground.address(self.table)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            q_norm: ground.address(self.q_norm)?,
            k_norm: ground.address(self.k_norm)?,
            q: ground.address(self.q)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
            soon_width: self.soon_width,
            soon_codes: self.soon_codes.map_or(Ok(0), |spot| ground.address(spot))?,
            soon_scales: self.soon_scales.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.look)(&raw, queue) }, of.why)
    }
}

/// Exchange the leading local keys and choose sixteen global candidates per mask
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rank {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 1..=64
    pub rows: i32,
    /// read: half [rows][202240 / cards], at a multiple of 16
    pub logits: Spot,
    /// work space: u64 [rows][256][16], at a multiple of 8
    pub partial: Spot,
    /// written: i32 [rows][16], at a multiple of 4
    pub ids: Spot,
    /// written: f32 [rows][16], at a multiple of 4
    pub scores: Spot,
}

#[repr(C)]
pub(crate) struct RawRank {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    logits: u64,
    partial: u64,
    ids: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawRank>() == 88 && std::mem::offset_of!(RawRank, scores) == 80);

impl Rank {
    pub const NAME: &'static str = "links_rank";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(202240), whole(cards))])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows), whole(256), whole(16)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 1..=64)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows, self.cards), 16)?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 8)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "logits", self.logits.first(Self::logits_bytes(self.rows, self.cards)))),
            Some((Use::Work, "partial", self.partial.first(Self::partial_bytes(self.rows)))),
            Some((Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::Out, "scores", self.scores.first(Self::scores_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRank> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRank {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            logits: ground.address(self.logits)?,
            partial: ground.address(self.partial)?,
            ids: ground.address(self.ids)?,
            scores: ground.address(self.scores)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.rank)(&raw, queue) }, of.why)
    }
}

/// draft's propose with just the selected rows from the two codebooks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Propose {
    /// 1..=16
    pub chats: i32,
    /// 1..=15
    pub steps: i32,
    pub tree: bool,
    /// 0..=100. what a score counts in the chance of a guess, in logs
    pub sharp: f32,
    /// 0..=100. what the noise of the target's draw counts, times the temperature
    pub luck: f32,
    /// 0..=100. the chance of none of the sixteen hangs so much on the last of them, and 1 - tail on all together
    pub tail: f32,
    /// -100..=100. its size, in logs
    pub miss: f32,
    /// -100..=100. what each degree of temperature adds to it
    pub warm: f32,
    /// -100..=100. and each step
    pub deeper: f32,
    /// 1..=64
    pub picks: i32,
    /// read: i32 [chats][5], at a multiple of 4
    pub requests: Spot,
    /// read: i32 [chats], at a multiple of 4; may be missing. accepted words behind the root
    pub extra: Option<Spot>,
    /// read: u32 [picks][8], at a multiple of 4. how the target's rows of this round were drawn, as in draw's doors
    pub dice: Spot,
    /// read: i32 [chats], at a multiple of 4
    pub anchor: Spot,
    /// read: i32 [chats * steps][16], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [chats * steps][16], at a multiple of 4
    pub scores: Spot,
    /// read: half [chats * steps][256], at a multiple of 16
    pub projected: Spot,
    /// read: half [chats][256], at a multiple of 16
    pub roots: Spot,
    /// read: half [chats * steps][16][256], at a multiple of 16
    pub before: Spot,
    /// read: half [chats * steps][16][256], at a multiple of 16
    pub after: Spot,
    /// work space: f32 [chats * steps][16][16], at a multiple of 4
    pub edges: Spot,
    /// written: i32 [chats][2 + (3 * steps)], at a multiple of 4. count, anchor, words, parents, and of each guess the chance that it is taken, a float. Count -1: a score is no number
    pub answer: Spot,
}

#[repr(C)]
pub(crate) struct RawPropose {
    chats: i32,
    steps: i32,
    tree: i32,
    sharp: f32,
    luck: f32,
    tail: f32,
    miss: f32,
    warm: f32,
    deeper: f32,
    picks: i32,
    requests: u64,
    extra: u64,
    dice: u64,
    anchor: u64,
    ids: u64,
    scores: u64,
    projected: u64,
    roots: u64,
    before: u64,
    after: u64,
    edges: u64,
    answer: u64,
}
const _: () = assert!(size_of::<RawPropose>() == 136 && std::mem::offset_of!(RawPropose, answer) == 128);

impl Propose {
    pub const NAME: &'static str = "links_propose";

    /// So many bytes `requests` has; none if the numbers make no size.
    pub fn requests_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(5)])
    }

    /// So many bytes `extra` has; none if the numbers make no size.
    pub fn extra_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `dice` has; none if the numbers make no size.
    pub fn dice_bytes(picks: i32) -> Option<u64> {
        bytes(32, &[whole(picks), whole(8)])
    }

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(steps)), whole(16)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(steps)), whole(16)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(steps)), whole(256)])
    }

    /// So many bytes `roots` has; none if the numbers make no size.
    pub fn roots_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[whole(chats), whole(256)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(steps)), whole(16), whole(256)])
    }

    /// So many bytes `after` has; none if the numbers make no size.
    pub fn after_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(steps)), whole(16), whole(256)])
    }

    /// So many bytes `edges` has; none if the numbers make no size.
    pub fn edges_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(steps)), whole(16), whole(16)])
    }

    /// So many bytes `answer` has; none if the numbers make no size.
    pub fn answer_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(32, &[whole(chats), plus(whole(2), times(whole(3), whole(steps)))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 1..=16)?;
        range("steps", &[self.steps], 1..=15)?;
        range("sharp", &[self.sharp], 0f32..=100f32)?;
        range("luck", &[self.luck], 0f32..=100f32)?;
        range("tail", &[self.tail], 0f32..=100f32)?;
        range("miss", &[self.miss], -100f32..=100f32)?;
        range("warm", &[self.warm], -100f32..=100f32)?;
        range("deeper", &[self.deeper], -100f32..=100f32)?;
        range("picks", &[self.picks], 1..=64)?;
        self.requests.takes("requests", Self::requests_bytes(self.chats), 4)?;
        self.extra.map_or(Ok(()), |spot| spot.takes("extra", Self::extra_bytes(self.chats), 4))?;
        self.dice.takes("dice", Self::dice_bytes(self.picks), 4)?;
        self.anchor.takes("anchor", Self::anchor_bytes(self.chats), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.chats, self.steps), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.chats, self.steps), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.chats, self.steps), 16)?;
        self.roots.takes("roots", Self::roots_bytes(self.chats), 16)?;
        self.before.takes("before", Self::before_bytes(self.chats, self.steps), 16)?;
        self.after.takes("after", Self::after_bytes(self.chats, self.steps), 16)?;
        self.edges.takes("edges", Self::edges_bytes(self.chats, self.steps), 4)?;
        self.answer.takes("answer", Self::answer_bytes(self.chats, self.steps), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "requests", self.requests.first(Self::requests_bytes(self.chats)))),
            self.extra.map(|spot| (Use::In, "extra", spot.first(Self::extra_bytes(self.chats)))),
            Some((Use::In, "dice", self.dice.first(Self::dice_bytes(self.picks)))),
            Some((Use::In, "anchor", self.anchor.first(Self::anchor_bytes(self.chats)))),
            Some((Use::In, "ids", self.ids.first(Self::ids_bytes(self.chats, self.steps)))),
            Some((Use::In, "scores", self.scores.first(Self::scores_bytes(self.chats, self.steps)))),
            Some((Use::In, "projected", self.projected.first(Self::projected_bytes(self.chats, self.steps)))),
            Some((Use::In, "roots", self.roots.first(Self::roots_bytes(self.chats)))),
            Some((Use::In, "before", self.before.first(Self::before_bytes(self.chats, self.steps)))),
            Some((Use::In, "after", self.after.first(Self::after_bytes(self.chats, self.steps)))),
            Some((Use::Work, "edges", self.edges.first(Self::edges_bytes(self.chats, self.steps)))),
            Some((Use::Out, "answer", self.answer.first(Self::answer_bytes(self.chats, self.steps)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPropose> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPropose {
            chats: self.chats,
            steps: self.steps,
            tree: i32::from(self.tree),
            sharp: self.sharp,
            luck: self.luck,
            tail: self.tail,
            miss: self.miss,
            warm: self.warm,
            deeper: self.deeper,
            picks: self.picks,
            requests: ground.address(self.requests)?,
            extra: self.extra.map_or(Ok(0), |spot| ground.address(spot))?,
            dice: ground.address(self.dice)?,
            anchor: ground.address(self.anchor)?,
            ids: ground.address(self.ids)?,
            scores: ground.address(self.scores)?,
            projected: ground.address(self.projected)?,
            roots: ground.address(self.roots)?,
            before: ground.address(self.before)?,
            after: ground.address(self.after)?,
            edges: ground.address(self.edges)?,
            answer: ground.address(self.answer)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.propose)(&raw, queue) }, of.why)
    }
}

/// One quarter of each field to the next board, or receive and gather four quarters
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage {
    /// 0..=3
    pub rank: i32,
    /// 0..=11. absolute partner, same lane
    pub peer: i32,
    /// 4096..=1073741824. multiple of 4096
    pub stride: i32,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box3: Spot,
    /// 1..=4092
    pub rows: i32,
    /// 0..=1
    pub send: i32,
    /// a round of writing: at most eight rows, and the packet names the same piece
    pub turn: bool,
    /// 1..=1048576
    pub groups: i32,
    /// read: i32 [8], at a multiple of 4. valid, first, chunk x2, piece x2, slot, rows
    pub meta: Spot,
    /// read and written: u8 [64 + (rows * 23133)], at a multiple of 16. 64-byte header then consecutive quarters
    pub rail: Spot,
    /// work space: u32 [(up((rows * 23133), 4096) / 4096) + 256], at a multiple of 4
    pub checks: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4; may be missing
    pub wide: Option<Spot>,
    /// read and written: f32 [rows][4], at a multiple of 4; may be missing
    pub pre: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub mirror: Option<Spot>,
    /// read and written: i32 [rows][2048], at a multiple of 4; may be missing
    pub blocks: Option<Spot>,
    /// read and written: i32 [rows][512], at a multiple of 4; may be missing
    pub chosen: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawStage {
    rank: i32,
    peer: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    send: i32,
    turn: i32,
    groups: i32,
    meta: u64,
    rail: u64,
    checks: u64,
    wide: u64,
    pre: u64,
    mirror: u64,
    blocks: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawStage>() == 128 && std::mem::offset_of!(RawStage, chosen) == 120);

impl Stage {
    pub const NAME: &'static str = "links_stage";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `rail` has; none if the numbers make no size.
    pub fn rail_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[plus(whole(64), times(whole(rows), whole(23133)))])
    }

    /// So many bytes `checks` has; none if the numbers make no size.
    pub fn checks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(over(up(times(whole(rows), whole(23133)), whole(4096)), whole(4096)), whole(256))])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mirror` has; none if the numbers make no size.
    pub fn mirror_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("peer", &[self.peer], 0..=11)?;
        range("stride", &[self.stride], 4096..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.stride), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.stride), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.stride), 16)?;
        range("rows", &[self.rows], 1..=4092)?;
        range("send", &[self.send], 0..=1)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.rail.takes("rail", Self::rail_bytes(self.rows), 16)?;
        self.checks.takes("checks", Self::checks_bytes(self.rows), 4)?;
        self.wide.map_or(Ok(()), |spot| spot.takes("wide", Self::wide_bytes(self.rows), 4))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.rows), 4))?;
        self.mirror.map_or(Ok(()), |spot| spot.takes("mirror", Self::mirror_bytes(self.groups), 16))?;
        self.blocks.map_or(Ok(()), |spot| spot.takes("blocks", Self::blocks_bytes(self.rows), 4))?;
        self.chosen.map_or(Ok(()), |spot| spot.takes("chosen", Self::chosen_bytes(self.rows), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.stride)))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.stride)))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.stride)))),
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::InOut, "rail", self.rail.first(Self::rail_bytes(self.rows)))),
            Some((Use::Work, "checks", self.checks.first(Self::checks_bytes(self.rows)))),
            self.wide.map(|spot| (Use::InOut, "wide", spot.first(Self::wide_bytes(self.rows)))),
            self.pre.map(|spot| (Use::InOut, "pre", spot.first(Self::pre_bytes(self.rows)))),
            self.mirror.map(|spot| (Use::InOut, "mirror", spot.first(Self::mirror_bytes(self.groups)))),
            self.blocks.map(|spot| (Use::InOut, "blocks", spot.first(Self::blocks_bytes(self.rows)))),
            self.chosen.map(|spot| (Use::InOut, "chosen", spot.first(Self::chosen_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawStage> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawStage {
            rank: self.rank,
            peer: self.peer,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            send: self.send,
            turn: i32::from(self.turn),
            groups: self.groups,
            meta: ground.address(self.meta)?,
            rail: ground.address(self.rail)?,
            checks: ground.address(self.checks)?,
            wide: self.wide.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            mirror: self.mirror.map_or(Ok(0), |spot| ground.address(spot))?,
            blocks: self.blocks.map_or(Ok(0), |spot| ground.address(spot))?,
            chosen: self.chosen.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.stage)(&raw, queue) }, of.why)
    }
}

/// Last board returns a checked piece and its chosen words to an earlier rank
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Receipt {
    /// 0..=1
    pub send: i32,
    /// 0..=11
    pub peer: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read and written: u8 [64], at a multiple of 16. ready, CRC32C and report
    pub rail: Spot,
    /// read and written: i32 [14], at a multiple of 4. piece x2, accepted, target x6, proposal x5
    pub report: Spot,
    /// read and written: u8 [16], at a multiple of 16. first words of the local box or a detached copy
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawReceipt {
    send: i32,
    peer: i32,
    meta: u64,
    rail: u64,
    report: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawReceipt>() == 40 && std::mem::offset_of!(RawReceipt, status) == 32);

impl Receipt {
    pub const NAME: &'static str = "links_receipt";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `rail` has; none if the numbers make no size.
    pub fn rail_bytes() -> Option<u64> {
        bytes(8, &[whole(64)])
    }

    /// So many bytes `report` has; none if the numbers make no size.
    pub fn report_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("send", &[self.send], 0..=1)?;
        range("peer", &[self.peer], 0..=11)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.rail.takes("rail", Self::rail_bytes(), 16)?;
        self.report.takes("report", Self::report_bytes(), 4)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::InOut, "rail", self.rail.first(Self::rail_bytes())),
            (Use::InOut, "report", self.report.first(Self::report_bytes())),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawReceipt> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawReceipt {
            send: self.send,
            peer: self.peer,
            meta: ground.address(self.meta)?,
            rail: ground.address(self.rail)?,
            report: ground.address(self.report)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.receipt)(&raw, queue) }, of.why)
    }
}

/// Transfer a multi-chat writing round (up to 4 chats, 8 rows) between boards
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageEight {
    /// 0..=3
    pub rank: i32,
    /// 0..=11
    pub peer: i32,
    /// 4096..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [256 + (6 * stride)], at a multiple of 16
    pub box3: Spot,
    /// 1..=8
    pub rows: i32,
    /// 1..=4
    pub chats: i32,
    /// 0..=1
    pub send: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=6
    pub rows0: i32,
    /// 0..=6
    pub rows1: i32,
    /// 0..=6
    pub rows2: i32,
    /// 0..=6
    pub rows3: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta1: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// read and written: u8 [64 + (rows * 23133)], at a multiple of 16
    pub rail: Spot,
    /// work space: u32 [(up((rows * 23133), 4096) / 4096) + 256], at a multiple of 4
    pub checks: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub pre: Spot,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub mirror0: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub mirror1: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub mirror2: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub mirror3: Option<Spot>,
    /// read and written: i32 [rows][2048], at a multiple of 4; may be missing
    pub blocks: Option<Spot>,
    /// read and written: i32 [rows][512], at a multiple of 4; may be missing
    pub chosen: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawStageEight {
    rank: i32,
    peer: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    chats: i32,
    send: i32,
    groups: i32,
    rows0: i32,
    rows1: i32,
    rows2: i32,
    rows3: i32,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    rail: u64,
    checks: u64,
    wide: u64,
    pre: u64,
    mirror0: u64,
    mirror1: u64,
    mirror2: u64,
    mirror3: u64,
    blocks: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawStageEight>() == 192 && std::mem::offset_of!(RawStageEight, chosen) == 184);

impl StageEight {
    pub const NAME: &'static str = "links_stage_eight";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(whole(6), whole(stride)))])
    }

    /// So many bytes `meta0` has; none if the numbers make no size.
    pub fn meta0_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `meta1` has; none if the numbers make no size.
    pub fn meta1_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `meta2` has; none if the numbers make no size.
    pub fn meta2_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `meta3` has; none if the numbers make no size.
    pub fn meta3_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `rail` has; none if the numbers make no size.
    pub fn rail_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[plus(whole(64), times(whole(rows), whole(23133)))])
    }

    /// So many bytes `checks` has; none if the numbers make no size.
    pub fn checks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(over(up(times(whole(rows), whole(23133)), whole(4096)), whole(4096)), whole(256))])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mirror0` has; none if the numbers make no size.
    pub fn mirror0_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `mirror1` has; none if the numbers make no size.
    pub fn mirror1_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `mirror2` has; none if the numbers make no size.
    pub fn mirror2_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `mirror3` has; none if the numbers make no size.
    pub fn mirror3_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("peer", &[self.peer], 0..=11)?;
        range("stride", &[self.stride], 4096..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.stride), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.stride), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.stride), 16)?;
        range("rows", &[self.rows], 1..=8)?;
        range("chats", &[self.chats], 1..=4)?;
        range("send", &[self.send], 0..=1)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("rows0", &[self.rows0], 1..=6)?;
        range("rows1", &[self.rows1], 0..=6)?;
        range("rows2", &[self.rows2], 0..=6)?;
        range("rows3", &[self.rows3], 0..=6)?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.map_or(Ok(()), |spot| spot.takes("meta1", Self::meta1_bytes(), 4))?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.rail.takes("rail", Self::rail_bytes(self.rows), 16)?;
        self.checks.takes("checks", Self::checks_bytes(self.rows), 4)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 4)?;
        self.mirror0.map_or(Ok(()), |spot| spot.takes("mirror0", Self::mirror0_bytes(self.groups), 16))?;
        self.mirror1.map_or(Ok(()), |spot| spot.takes("mirror1", Self::mirror1_bytes(self.groups), 16))?;
        self.mirror2.map_or(Ok(()), |spot| spot.takes("mirror2", Self::mirror2_bytes(self.groups), 16))?;
        self.mirror3.map_or(Ok(()), |spot| spot.takes("mirror3", Self::mirror3_bytes(self.groups), 16))?;
        self.blocks.map_or(Ok(()), |spot| spot.takes("blocks", Self::blocks_bytes(self.rows), 4))?;
        self.chosen.map_or(Ok(()), |spot| spot.takes("chosen", Self::chosen_bytes(self.rows), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.stride)))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.stride)))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.stride)))),
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            self.meta1.map(|spot| (Use::In, "meta1", spot.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::InOut, "rail", self.rail.first(Self::rail_bytes(self.rows)))),
            Some((Use::Work, "checks", self.checks.first(Self::checks_bytes(self.rows)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::InOut, "pre", self.pre.first(Self::pre_bytes(self.rows)))),
            self.mirror0.map(|spot| (Use::InOut, "mirror0", spot.first(Self::mirror0_bytes(self.groups)))),
            self.mirror1.map(|spot| (Use::InOut, "mirror1", spot.first(Self::mirror1_bytes(self.groups)))),
            self.mirror2.map(|spot| (Use::InOut, "mirror2", spot.first(Self::mirror2_bytes(self.groups)))),
            self.mirror3.map(|spot| (Use::InOut, "mirror3", spot.first(Self::mirror3_bytes(self.groups)))),
            self.blocks.map(|spot| (Use::InOut, "blocks", spot.first(Self::blocks_bytes(self.rows)))),
            self.chosen.map(|spot| (Use::InOut, "chosen", spot.first(Self::chosen_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawStageEight> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawStageEight {
            rank: self.rank,
            peer: self.peer,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            chats: self.chats,
            send: self.send,
            groups: self.groups,
            rows0: self.rows0,
            rows1: self.rows1,
            rows2: self.rows2,
            rows3: self.rows3,
            meta0: ground.address(self.meta0)?,
            meta1: self.meta1.map_or(Ok(0), |spot| ground.address(spot))?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            rail: ground.address(self.rail)?,
            checks: ground.address(self.checks)?,
            wide: ground.address(self.wide)?,
            pre: ground.address(self.pre)?,
            mirror0: self.mirror0.map_or(Ok(0), |spot| ground.address(spot))?,
            mirror1: self.mirror1.map_or(Ok(0), |spot| ground.address(spot))?,
            mirror2: self.mirror2.map_or(Ok(0), |spot| ground.address(spot))?,
            mirror3: self.mirror3.map_or(Ok(0), |spot| ground.address(spot))?,
            blocks: self.blocks.map_or(Ok(0), |spot| ground.address(spot))?,
            chosen: self.chosen.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.stage_eight)(&raw, queue) }, of.why)
    }
}

/// Last board returns a checked multi-chat piece (2..=4 chats, 56 bytes each)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReceiptMulti {
    /// 0..=1
    pub send: i32,
    /// 0..=11
    pub peer: i32,
    /// 2..=4
    pub chats: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4
    pub meta1: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// read and written: u8 [256], at a multiple of 16
    pub rail: Spot,
    /// read and written: i32 [chats][14], at a multiple of 4
    pub report: Spot,
    /// read and written: u8 [16], at a multiple of 16
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawReceiptMulti {
    send: i32,
    peer: i32,
    chats: i32,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    rail: u64,
    report: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawReceiptMulti>() == 72 && std::mem::offset_of!(RawReceiptMulti, status) == 64);

impl ReceiptMulti {
    pub const NAME: &'static str = "links_receipt_multi";

    /// So many bytes `meta0` has; none if the numbers make no size.
    pub fn meta0_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `meta1` has; none if the numbers make no size.
    pub fn meta1_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `meta2` has; none if the numbers make no size.
    pub fn meta2_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `meta3` has; none if the numbers make no size.
    pub fn meta3_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `rail` has; none if the numbers make no size.
    pub fn rail_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `report` has; none if the numbers make no size.
    pub fn report_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(14)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("send", &[self.send], 0..=1)?;
        range("peer", &[self.peer], 0..=11)?;
        range("chats", &[self.chats], 2..=4)?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.takes("meta1", Self::meta1_bytes(), 4)?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.rail.takes("rail", Self::rail_bytes(), 16)?;
        self.report.takes("report", Self::report_bytes(self.chats), 4)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            Some((Use::In, "meta1", self.meta1.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::InOut, "rail", self.rail.first(Self::rail_bytes()))),
            Some((Use::InOut, "report", self.report.first(Self::report_bytes(self.chats)))),
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawReceiptMulti> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawReceiptMulti {
            send: self.send,
            peer: self.peer,
            chats: self.chats,
            meta0: ground.address(self.meta0)?,
            meta1: ground.address(self.meta1)?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            rail: ground.address(self.rail)?,
            report: ground.address(self.report)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.receipt_multi)(&raw, queue) }, of.why)
    }
}

/// Multiply a prompt shard and put its FP32 sums on each row owner
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deal {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 81..=8192
    pub rows: i32,
    /// 1024..=9984
    pub width: i32,
    /// read: u4 [6656][width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [6656][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
}

#[repr(C)]
pub(crate) struct RawDeal {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    width: i32,
    codes: u64,
    scales: u64,
    input: u64,
}
const _: () = assert!(size_of::<RawDeal>() == 80 && std::mem::offset_of!(RawDeal, input) == 72);

impl Deal {
    pub const NAME: &'static str = "links_deal";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(width: i32) -> Option<u64> {
        bytes(4, &[whole(6656), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(6656), over(whole(width), whole(16))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 81..=8192)?;
        range("width", &[self.width], 1024..=9984)?;
        self.codes.takes("codes", Self::codes_bytes(self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.width)))),
            Some((Use::In, "scales", self.scales.first(Self::scales_bytes(self.width)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDeal> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDeal {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            input: ground.address(self.input)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.deal)(&raw, queue) }, of.why)
    }
}

/// Sum and normalize owned tiles, then distribute the normalized rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Own {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 81..=8192
    pub rows: i32,
    pub factor: f32,
    pub post_eps: f32,
    pub next_eps: f32,
    pub next_gemma: bool,
    /// read and written: half [rows][6656], at a multiple of 16
    pub past: Spot,
    /// read: half [6656], at a multiple of 16
    pub post: Spot,
    /// read: half [6656], at a multiple of 16
    pub next: Spot,
    /// written: half [rows][6656], at a multiple of 16
    pub hidden: Spot,
    /// written: half [rows][6656], at a multiple of 16
    pub peer0: Spot,
    /// written: half [rows][6656], at a multiple of 16; may be missing
    pub peer1: Option<Spot>,
    /// written: half [rows][6656], at a multiple of 16; may be missing
    pub peer2: Option<Spot>,
    /// 0..=9984
    pub columns: i32,
    /// 0..=128
    pub kv_columns: i32,
    pub scale: [f32; 4],
    /// read: u4 [(2 * columns) + (2 * kv_columns)][6656], at a multiple of 16; may be missing
    pub codes: Option<Spot>,
    /// read: u8 [(2 * columns) + (2 * kv_columns)][416], at a multiple of 16; may be missing
    pub scales: Option<Spot>,
    /// written: half [rows][columns], at a multiple of 16; may be missing
    pub q: Option<Spot>,
    /// written: half [rows][columns], at a multiple of 16; may be missing
    pub gate: Option<Spot>,
    /// written: half [rows][kv_columns], at a multiple of 16; may be missing
    pub k: Option<Spot>,
    /// written: half [rows][kv_columns], at a multiple of 16; may be missing
    pub v: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawOwn {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    factor: f32,
    post_eps: f32,
    next_eps: f32,
    next_gemma: i32,
    past: u64,
    post: u64,
    next: u64,
    hidden: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
    columns: i32,
    kv_columns: i32,
    scale: [f32; 4],
    codes: u64,
    scales: u64,
    q: u64,
    gate: u64,
    k: u64,
    v: u64,
}
const _: () = assert!(size_of::<RawOwn>() == 200 && std::mem::offset_of!(RawOwn, v) == 192);

impl Own {
    pub const NAME: &'static str = "links_own";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(16, &[whole(6656)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(16, &[whole(6656)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `peer0` has; none if the numbers make no size.
    pub fn peer0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `peer1` has; none if the numbers make no size.
    pub fn peer1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `peer2` has; none if the numbers make no size.
    pub fn peer2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, kv_columns: i32) -> Option<u64> {
        bytes(4, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), whole(6656)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, kv_columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), whole(416)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 81..=8192)?;
        self.past.takes("past", Self::past_bytes(self.rows), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.next.takes("next", Self::next_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.peer0.takes("peer0", Self::peer0_bytes(self.rows), 16)?;
        self.peer1.map_or(Ok(()), |spot| spot.takes("peer1", Self::peer1_bytes(self.rows), 16))?;
        self.peer2.map_or(Ok(()), |spot| spot.takes("peer2", Self::peer2_bytes(self.rows), 16))?;
        range("columns", &[self.columns], 0..=9984)?;
        range("kv_columns", &[self.kv_columns], 0..=128)?;
        self.codes.map_or(Ok(()), |spot| spot.takes("codes", Self::codes_bytes(self.columns, self.kv_columns), 16))?;
        self.scales.map_or(Ok(()), |spot| spot.takes("scales", Self::scales_bytes(self.columns, self.kv_columns), 16))?;
        self.q.map_or(Ok(()), |spot| spot.takes("q", Self::q_bytes(self.rows, self.columns), 16))?;
        self.gate.map_or(Ok(()), |spot| spot.takes("gate", Self::gate_bytes(self.rows, self.columns), 16))?;
        self.k.map_or(Ok(()), |spot| spot.takes("k", Self::k_bytes(self.rows, self.kv_columns), 16))?;
        self.v.map_or(Ok(()), |spot| spot.takes("v", Self::v_bytes(self.rows, self.kv_columns), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "past", self.past.first(Self::past_bytes(self.rows)))),
            Some((Use::In, "post", self.post.first(Self::post_bytes()))),
            Some((Use::In, "next", self.next.first(Self::next_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Out, "peer0", self.peer0.first(Self::peer0_bytes(self.rows)))),
            self.peer1.map(|spot| (Use::Out, "peer1", spot.first(Self::peer1_bytes(self.rows)))),
            self.peer2.map(|spot| (Use::Out, "peer2", spot.first(Self::peer2_bytes(self.rows)))),
            self.codes.map(|spot| (Use::In, "codes", spot.first(Self::codes_bytes(self.columns, self.kv_columns)))),
            self.scales.map(|spot| (Use::In, "scales", spot.first(Self::scales_bytes(self.columns, self.kv_columns)))),
            self.q.map(|spot| (Use::Out, "q", spot.first(Self::q_bytes(self.rows, self.columns)))),
            self.gate.map(|spot| (Use::Out, "gate", spot.first(Self::gate_bytes(self.rows, self.columns)))),
            self.k.map(|spot| (Use::Out, "k", spot.first(Self::k_bytes(self.rows, self.kv_columns)))),
            self.v.map(|spot| (Use::Out, "v", spot.first(Self::v_bytes(self.rows, self.kv_columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawOwn> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawOwn {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            factor: self.factor,
            post_eps: self.post_eps,
            next_eps: self.next_eps,
            next_gemma: i32::from(self.next_gemma),
            past: ground.address(self.past)?,
            post: ground.address(self.post)?,
            next: ground.address(self.next)?,
            hidden: ground.address(self.hidden)?,
            peer0: ground.address(self.peer0)?,
            peer1: self.peer1.map_or(Ok(0), |spot| ground.address(spot))?,
            peer2: self.peer2.map_or(Ok(0), |spot| ground.address(spot))?,
            columns: self.columns,
            kv_columns: self.kv_columns,
            scale: self.scale,
            codes: self.codes.map_or(Ok(0), |spot| ground.address(spot))?,
            scales: self.scales.map_or(Ok(0), |spot| ground.address(spot))?,
            q: self.q.map_or(Ok(0), |spot| ground.address(spot))?,
            gate: self.gate.map_or(Ok(0), |spot| ground.address(spot))?,
            k: self.k.map_or(Ok(0), |spot| ground.address(spot))?,
            v: self.v.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.own)(&raw, queue) }, of.why)
    }
}

/// Share the projected draft features or the residual of a final selected row
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 1..=8192
    pub rows: i32,
    /// 0..=8191. row offset before slicing
    pub first: i32,
    /// read and written: half [rows][6656], at a multiple of 16
    pub local: Spot,
    /// written: half [rows][6656], at a multiple of 16
    pub peer0: Spot,
    /// written: half [rows][6656], at a multiple of 16; may be missing
    pub peer1: Option<Spot>,
    /// written: half [rows][6656], at a multiple of 16; may be missing
    pub peer2: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSpread {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    first: i32,
    local: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
}
const _: () = assert!(size_of::<RawSpread>() == 88 && std::mem::offset_of!(RawSpread, peer2) == 80);

impl Spread {
    pub const NAME: &'static str = "links_spread";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `local` has; none if the numbers make no size.
    pub fn local_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `peer0` has; none if the numbers make no size.
    pub fn peer0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `peer1` has; none if the numbers make no size.
    pub fn peer1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `peer2` has; none if the numbers make no size.
    pub fn peer2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 1..=8192)?;
        range("first", &[self.first], 0..=8191)?;
        self.local.takes("local", Self::local_bytes(self.rows), 16)?;
        self.peer0.takes("peer0", Self::peer0_bytes(self.rows), 16)?;
        self.peer1.map_or(Ok(()), |spot| spot.takes("peer1", Self::peer1_bytes(self.rows), 16))?;
        self.peer2.map_or(Ok(()), |spot| spot.takes("peer2", Self::peer2_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "local", self.local.first(Self::local_bytes(self.rows)))),
            Some((Use::Out, "peer0", self.peer0.first(Self::peer0_bytes(self.rows)))),
            self.peer1.map(|spot| (Use::Out, "peer1", spot.first(Self::peer1_bytes(self.rows)))),
            self.peer2.map(|spot| (Use::Out, "peer2", spot.first(Self::peer2_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSpread> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSpread {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            first: self.first,
            local: ground.address(self.local)?,
            peer0: ground.address(self.peer0)?,
            peer1: self.peer1.map_or(Ok(0), |spot| ground.address(spot))?,
            peer2: self.peer2.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spread)(&raw, queue) }, of.why)
    }
}

/// Keep one of five residuals on the row owner
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tap {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 81..=8192
    pub rows: i32,
    /// 0..=4
    pub tap: i32,
    /// read: half [rows][6656], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][5][6656], at a multiple of 16
    pub taps: Spot,
}

#[repr(C)]
pub(crate) struct RawTap {
    rank: i32,
    cards: i32,
    rows: i32,
    tap: i32,
    input: u64,
    taps: u64,
}
const _: () = assert!(size_of::<RawTap>() == 32 && std::mem::offset_of!(RawTap, taps) == 24);

impl Tap {
    pub const NAME: &'static str = "links_tap";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 81..=8192)?;
        range("tap", &[self.tap], 0..=4)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::Out, "taps", self.taps.first(Self::taps_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTap> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTap {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            tap: self.tap,
            input: ground.address(self.input)?,
            taps: ground.address(self.taps)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.tap)(&raw, queue) }, of.why)
    }
}

/// Project the five taps of the owned rows in the retained window
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Features {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=8192
    pub rows: i32,
    /// 0..=8191
    pub first: i32,
    pub scale: f32,
    /// read: half [rows][5][6656], at a multiple of 16
    pub taps: Spot,
    /// read: u4 [6656][33280], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [6656][2080], at a multiple of 16
    pub scales: Spot,
    /// written: half [rows][6656], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFeatures {
    rank: i32,
    cards: i32,
    rows: i32,
    first: i32,
    scale: f32,
    taps: u64,
    codes: u64,
    scales: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFeatures>() == 56 && std::mem::offset_of!(RawFeatures, output) == 48);

impl Features {
    pub const NAME: &'static str = "links_features";

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5), whole(6656)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(4, &[whole(6656), whole(33280)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(8, &[whole(6656), whole(2080)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 1..=8192)?;
        range("first", &[self.first], 0..=8191)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows), 16)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "taps", self.taps.first(Self::taps_bytes(self.rows))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFeatures> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFeatures {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            first: self.first,
            scale: self.scale,
            taps: ground.address(self.taps)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.features)(&raw, queue) }, of.why)
    }
}

/// FP32 routed sum in rank order before the shared branch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenSum {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=4096
    pub rows: i32,
    /// read and written: f32 [rows][2048], at a multiple of 4
    pub routed: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub gate: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub up: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenSum {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    routed: u64,
    gate: u64,
    up: u64,
}
const _: () = assert!(size_of::<RawQwenSum>() == 88 && std::mem::offset_of!(RawQwenSum, up) == 80);

impl QwenSum {
    pub const NAME: &'static str = "links_qwen_sum";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `routed` has; none if the numbers make no size.
    pub fn routed_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(2048)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=4096)?;
        self.routed.takes("routed", Self::routed_bytes(self.rows), 4)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "routed", self.routed.first(Self::routed_bytes(self.rows)))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenSum> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenSum {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            routed: ground.address(self.routed)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_sum)(&raw, queue) }, of.why)
    }
}

/// Compare FP32 winners with global word numbers
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenBest {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=8
    pub rows: i32,
    /// 0..=248319
    pub first: i32,
    /// 1..=124160
    pub width: i32,
    /// read: f32 [rows][width], at a multiple of 4
    pub scores: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub local: Spot,
    /// written: i32 [rows], at a multiple of 4
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenBest {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    first: i32,
    width: i32,
    scores: u64,
    local: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawQwenBest>() == 96 && std::mem::offset_of!(RawQwenBest, best) == 88);

impl QwenBest {
    pub const NAME: &'static str = "links_qwen_best";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(width)])
    }

    /// So many bytes `local` has; none if the numbers make no size.
    pub fn local_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=8)?;
        range("first", &[self.first], 0..=248319)?;
        range("width", &[self.width], 1..=124160)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.width), 4)?;
        self.local.takes("local", Self::local_bytes(self.rows), 4)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows, self.width)))),
            Some((Use::In, "local", self.local.first(Self::local_bytes(self.rows)))),
            Some((Use::Out, "best", self.best.first(Self::best_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenBest> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenBest {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            first: self.first,
            width: self.width,
            scores: ground.address(self.scores)?,
            local: ground.address(self.local)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_best)(&raw, queue) }, of.why)
    }
}

/// Gather unrounded pairs of half scores in rank order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenScores {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=8
    pub rows: i32,
    /// 62080..=124160
    pub width: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// written: half [cards][rows][width], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenScores {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    width: i32,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenScores>() == 80 && std::mem::offset_of!(RawQwenScores, output) == 72);

impl QwenScores {
    pub const NAME: &'static str = "links_qwen_scores";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(cards: i32, rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(rows), whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=8)?;
        range("width", &[self.width], 62080..=124160)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.cards, self.rows, self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.cards, self.rows, self.width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenScores> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenScores {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_scores)(&raw, queue) }, of.why)
    }
}

/// Project directly into the mails, write a triple or MTP residual and read the next input
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoWide {
    /// 3072..=3072
    pub columns: i32,
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub most: i32,
    /// 1..=4096
    pub rows: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 384..=6144
    pub width: i32,
    /// 1..=3
    pub streams: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [3072][width], at a multiple of 16
    pub matrix: Spot,
    /// read and written: half [rows][streams][3072], at a multiple of 16
    pub wide: Spot,
    /// read: half [3], at a multiple of 16; may be missing
    pub write: Option<Spot>,
    /// read: half [3], at a multiple of 16; may be missing
    pub retention: Option<Spot>,
    /// read: half [rows][3072], at a multiple of 16; may be missing
    pub routed: Option<Spot>,
    /// read: half [3], at a multiple of 16; may be missing
    pub read: Option<Spot>,
    /// read: half [3072], at a multiple of 16; may be missing
    pub norm: Option<Spot>,
    /// written: half [rows][3072], at a multiple of 16; may be missing
    pub output: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawNanoWide {
    columns: i32,
    rank: i32,
    cards: i32,
    most: i32,
    rows: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    width: i32,
    streams: i32,
    input: u64,
    matrix: u64,
    wide: u64,
    write: u64,
    retention: u64,
    routed: u64,
    read: u64,
    norm: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoWide>() == 144 && std::mem::offset_of!(RawNanoWide, output) == 136);

impl NanoWide {
    pub const NAME: &'static str = "links_nano_wide";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(3072), whole(width)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32, streams: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(streams), whole(3072)])
    }

    /// So many bytes `write` has; none if the numbers make no size.
    pub fn write_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `retention` has; none if the numbers make no size.
    pub fn retention_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `routed` has; none if the numbers make no size.
    pub fn routed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `read` has; none if the numbers make no size.
    pub fn read_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(3072)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("columns", &[self.columns], 3072..=3072)?;
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=4096)?;
        range("rows", &[self.rows], 1..=4096)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("width", &[self.width], 384..=6144)?;
        range("streams", &[self.streams], 1..=3)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.width), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows, self.streams), 16)?;
        self.write.map_or(Ok(()), |spot| spot.takes("write", Self::write_bytes(), 16))?;
        self.retention.map_or(Ok(()), |spot| spot.takes("retention", Self::retention_bytes(), 16))?;
        self.routed.map_or(Ok(()), |spot| spot.takes("routed", Self::routed_bytes(self.rows), 16))?;
        self.read.map_or(Ok(()), |spot| spot.takes("read", Self::read_bytes(), 16))?;
        self.norm.map_or(Ok(()), |spot| spot.takes("norm", Self::norm_bytes(), 16))?;
        self.output.map_or(Ok(()), |spot| spot.takes("output", Self::output_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.width)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows, self.streams)))),
            self.write.map(|spot| (Use::In, "write", spot.first(Self::write_bytes()))),
            self.retention.map(|spot| (Use::In, "retention", spot.first(Self::retention_bytes()))),
            self.routed.map(|spot| (Use::In, "routed", spot.first(Self::routed_bytes(self.rows)))),
            self.read.map(|spot| (Use::In, "read", spot.first(Self::read_bytes()))),
            self.norm.map(|spot| (Use::In, "norm", spot.first(Self::norm_bytes()))),
            self.output.map(|spot| (Use::Out, "output", spot.first(Self::output_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoWide> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoWide {
            columns: self.columns,
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            rows: self.rows,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            width: self.width,
            streams: self.streams,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            wide: ground.address(self.wide)?,
            write: self.write.map_or(Ok(0), |spot| ground.address(spot))?,
            retention: self.retention.map_or(Ok(0), |spot| ground.address(spot))?,
            routed: self.routed.map_or(Ok(0), |spot| ground.address(spot))?,
            read: self.read.map_or(Ok(0), |spot| ground.address(spot))?,
            norm: self.norm.map_or(Ok(0), |spot| ground.address(spot))?,
            output: self.output.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_wide)(&raw, queue) }, of.why)
    }
}

/// Send the expert sums, add in rank order, RMS and project back from 768
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoLatent {
    /// 768..=768
    pub columns: i32,
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub most: i32,
    /// 1..=4096
    pub rows: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// read: half [rows][768], at a multiple of 16
    pub input: Spot,
    /// read: half [768], at a multiple of 16
    pub norm: Spot,
    /// read: half [3072][768], at a multiple of 16
    pub matrix: Spot,
    /// work space: half [rows][768], at a multiple of 16
    pub mid: Spot,
    /// written: half [rows][3072], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoLatent {
    columns: i32,
    rank: i32,
    cards: i32,
    most: i32,
    rows: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    input: u64,
    norm: u64,
    matrix: u64,
    mid: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoLatent>() == 104 && std::mem::offset_of!(RawNanoLatent, output) == 96);

impl NanoLatent {
    pub const NAME: &'static str = "links_nano_latent";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(768)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(3072), whole(768)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("columns", &[self.columns], 768..=768)?;
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=4096)?;
        range("rows", &[self.rows], 1..=4096)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::Work, "mid", self.mid.first(Self::mid_bytes(self.rows)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoLatent> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoLatent {
            columns: self.columns,
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            rows: self.rows,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            input: ground.address(self.input)?,
            norm: ground.address(self.norm)?,
            matrix: ground.address(self.matrix)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_latent)(&raw, queue) }, of.why)
    }
}

/// Exchange rank outputs and update four residual streams while fetching the next HC weights
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Carry {
    /// 1..=6
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub status: Spot,
    /// read and written: u8 [496128], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [496128], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [496128], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [496128], at a multiple of 16
    pub mail3: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub partial: Spot,
    /// read: f32 [rows][20], at a multiple of 4
    pub mix: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// read: u8 [1966080], at a multiple of 16; may be missing. 24 by 20480 FP32, first in the next HC span
    pub ahead: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawCarry {
    rows: i32,
    rank: i32,
    status: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    partial: u64,
    mix: u64,
    wide: u64,
    ahead: u64,
}
const _: () = assert!(size_of::<RawCarry>() == 80 && std::mem::offset_of!(RawCarry, ahead) == 72);

impl Carry {
    pub const NAME: &'static str = "links_carry";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(496128)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(496128)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(496128)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(496128)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `ahead` has; none if the numbers make no size.
    pub fn ahead_bytes() -> Option<u64> {
        bytes(8, &[whole(1966080)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 4)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.ahead.map_or(Ok(()), |spot| spot.takes("ahead", Self::ahead_bytes(), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            Some((Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes()))),
            Some((Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes()))),
            Some((Use::In, "partial", self.partial.first(Self::partial_bytes(self.rows)))),
            Some((Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            self.ahead.map(|spot| (Use::In, "ahead", spot.first(Self::ahead_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawCarry> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawCarry {
            rows: self.rows,
            rank: self.rank,
            status: ground.address(self.status)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            partial: ground.address(self.partial)?,
            mix: ground.address(self.mix)?,
            wide: ground.address(self.wide)?,
            ahead: self.ahead.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.carry)(&raw, queue) }, of.why)
    }
}

/// Sum of the parts over four cards, the four streams, and the next half's normalized input
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SixSettle {
    /// 1..=6
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault
    pub status: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail3: Spot,
    /// read: half [rows][5120], at a multiple of 16. the attention's or the shared expert's
    pub part: Spot,
    /// read: half [rows * 6][5120], at a multiple of 4; may be missing
    pub routes: Option<Spot>,
    /// read: f32 [rows][6], at a multiple of 4; may be missing
    pub weights: Option<Spot>,
    /// read: f32 [rows][20], at a multiple of 16. this half's four gains, then its transport
    pub mix: Spot,
    /// read: f32 [rows][4], at a multiple of 16. how the next half reads the streams
    pub pre: Spot,
    /// read: u8 [1976832], at a multiple of 256. the next half's fn, scales, bases and norm
    pub next: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// written: f32 [6][80][32], at a multiple of 16. for the coefficients that come after this half's: experts.six_moe or attention.latent_attend
    pub sums: Spot,
    /// read and written: u32 [60][64], at a multiple of 32. the rows' squares strip by strip, FP32, eight in every 256 bytes; their sign says in which launch they were written
    pub told: Spot,
}

#[repr(C)]
pub(crate) struct RawSixSettle {
    rows: i32,
    rank: i32,
    status: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    part: u64,
    routes: u64,
    weights: u64,
    mix: u64,
    pre: u64,
    next: u64,
    wide: u64,
    hidden: u64,
    sums: u64,
    told: u64,
}
const _: () = assert!(size_of::<RawSixSettle>() == 128 && std::mem::offset_of!(RawSixSettle, told) == 120);

impl SixSettle {
    pub const NAME: &'static str = "links_six_settle";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(80), whole(32)])
    }

    /// So many bytes `told` has; none if the numbers make no size.
    pub fn told_bytes() -> Option<u64> {
        bytes(32, &[whole(60), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(self.rows), 16)?;
        self.routes.map_or(Ok(()), |spot| spot.takes("routes", Self::routes_bytes(self.rows), 4))?;
        self.weights.map_or(Ok(()), |spot| spot.takes("weights", Self::weights_bytes(self.rows), 4))?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.next.takes("next", Self::next_bytes(), 256)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.told.takes("told", Self::told_bytes(), 32)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            Some((Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes()))),
            Some((Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes()))),
            Some((Use::In, "part", self.part.first(Self::part_bytes(self.rows)))),
            self.routes.map(|spot| (Use::In, "routes", spot.first(Self::routes_bytes(self.rows)))),
            self.weights.map(|spot| (Use::In, "weights", spot.first(Self::weights_bytes(self.rows)))),
            Some((Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows)))),
            Some((Use::In, "pre", self.pre.first(Self::pre_bytes(self.rows)))),
            Some((Use::In, "next", self.next.first(Self::next_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Out, "sums", self.sums.first(Self::sums_bytes()))),
            Some((Use::InOut, "told", self.told.first(Self::told_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSixSettle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSixSettle {
            rows: self.rows,
            rank: self.rank,
            status: ground.address(self.status)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            part: ground.address(self.part)?,
            routes: self.routes.map_or(Ok(0), |spot| ground.address(spot))?,
            weights: self.weights.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: ground.address(self.mix)?,
            pre: ground.address(self.pre)?,
            next: ground.address(self.next)?,
            wide: ground.address(self.wide)?,
            hidden: ground.address(self.hidden)?,
            sums: ground.address(self.sums)?,
            told: ground.address(self.told)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.six_settle)(&raw, queue) }, of.why)
    }
}

/// The same behind an expert layer whose missing experts the processor computes: each card adds its quarter of the processor's sums
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostSettle {
    /// 1..=6
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub status: Spot,
    /// read and written: u8 [491520], at a multiple of 16. as six_settle's, and the same ones
    pub mail0: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail3: Spot,
    /// read: half [rows][5120], at a multiple of 16. the shared expert's
    pub part: Spot,
    /// read: half [rows * 6][5120], at a multiple of 4
    pub routes: Spot,
    /// read: f32 [rows][6], at a multiple of 4
    pub weights: Spot,
    /// read: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub next: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// written: f32 [6][80][32], at a multiple of 16
    pub sums: Spot,
    /// read and written: u32 [60][64], at a multiple of 32
    pub told: Spot,
    /// read: u32 [4], at a multiple of 16. from experts.host_six
    pub asked: Spot,
    /// read: u32 [22020096], at a multiple of 16
    pub reply: Spot,
    /// read: u32 [1], at a multiple of 4. the round's own number
    pub turn: Spot,
    /// 0..=39
    pub layer: i32,
}

#[repr(C)]
pub(crate) struct RawHostSettle {
    rows: i32,
    rank: i32,
    status: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    part: u64,
    routes: u64,
    weights: u64,
    mix: u64,
    pre: u64,
    next: u64,
    wide: u64,
    hidden: u64,
    sums: u64,
    told: u64,
    asked: u64,
    reply: u64,
    turn: u64,
    layer: i32,
}
const _: () = assert!(size_of::<RawHostSettle>() == 160 && std::mem::offset_of!(RawHostSettle, layer) == 152);

impl HostSettle {
    pub const NAME: &'static str = "links_host_settle";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(80), whole(32)])
    }

    /// So many bytes `told` has; none if the numbers make no size.
    pub fn told_bytes() -> Option<u64> {
        bytes(32, &[whole(60), whole(64)])
    }

    /// So many bytes `asked` has; none if the numbers make no size.
    pub fn asked_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `reply` has; none if the numbers make no size.
    pub fn reply_bytes() -> Option<u64> {
        bytes(32, &[whole(22020096)])
    }

    /// So many bytes `turn` has; none if the numbers make no size.
    pub fn turn_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(self.rows), 16)?;
        self.routes.takes("routes", Self::routes_bytes(self.rows), 4)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.next.takes("next", Self::next_bytes(), 256)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.told.takes("told", Self::told_bytes(), 32)?;
        self.asked.takes("asked", Self::asked_bytes(), 16)?;
        self.reply.takes("reply", Self::reply_bytes(), 16)?;
        self.turn.takes("turn", Self::turn_bytes(), 4)?;
        range("layer", &[self.layer], 0..=39)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes())),
            (Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes())),
            (Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes())),
            (Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes())),
            (Use::In, "part", self.part.first(Self::part_bytes(self.rows))),
            (Use::In, "routes", self.routes.first(Self::routes_bytes(self.rows))),
            (Use::In, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::In, "next", self.next.first(Self::next_bytes())),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::Out, "sums", self.sums.first(Self::sums_bytes())),
            (Use::InOut, "told", self.told.first(Self::told_bytes())),
            (Use::In, "asked", self.asked.first(Self::asked_bytes())),
            (Use::In, "reply", self.reply.first(Self::reply_bytes())),
            (Use::In, "turn", self.turn.first(Self::turn_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawHostSettle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawHostSettle {
            rows: self.rows,
            rank: self.rank,
            status: ground.address(self.status)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            part: ground.address(self.part)?,
            routes: ground.address(self.routes)?,
            weights: ground.address(self.weights)?,
            mix: ground.address(self.mix)?,
            pre: ground.address(self.pre)?,
            next: ground.address(self.next)?,
            wide: ground.address(self.wide)?,
            hidden: ground.address(self.hidden)?,
            sums: ground.address(self.sums)?,
            told: ground.address(self.told)?,
            asked: ground.address(self.asked)?,
            reply: ground.address(self.reply)?,
            turn: ground.address(self.turn)?,
            layer: self.layer,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.host_settle)(&raw, queue) }, of.why)
    }
}

/// Four cards' quarters of the Engram's five vectors side by side
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SixGather {
    /// 1..=6
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault
    pub status: Spot,
    /// read and written: u8 [614656], at a multiple of 16. words 0 to 63 begin as zero, all others as 0x7f7f7f7f
    pub mail0: Spot,
    /// read and written: u8 [614656], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [614656], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [614656], at a multiple of 16
    pub mail3: Spot,
    /// read: half [rows][6400], at a multiple of 16
    pub part: Spot,
    /// written: half [rows][25600], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSixGather {
    rows: i32,
    rank: i32,
    status: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    part: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSixGather>() == 64 && std::mem::offset_of!(RawSixGather, output) == 56);

impl SixGather {
    pub const NAME: &'static str = "links_six_gather";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(614656)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(614656)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(614656)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(614656)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6400)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(25600)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes())),
            (Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes())),
            (Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes())),
            (Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes())),
            (Use::In, "part", self.part.first(Self::part_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSixGather> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSixGather {
            rows: self.rows,
            rank: self.rank,
            status: ground.address(self.status)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            part: ground.address(self.part)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.six_gather)(&raw, queue) }, of.why)
    }
}

/// links_six_settle fused with state_tap of the updated streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SixSettleTap {
    /// 1..=6
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub status: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail3: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub part: Spot,
    /// read: half [rows * 6][5120], at a multiple of 4; may be missing
    pub routes: Option<Spot>,
    /// read: f32 [rows][6], at a multiple of 4; may be missing
    pub weights: Option<Spot>,
    /// read: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub next: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// written: f32 [6][80][32], at a multiple of 16
    pub sums: Spot,
    /// read and written: u32 [60][64], at a multiple of 32
    pub told: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub tap: Spot,
}

#[repr(C)]
pub(crate) struct RawSixSettleTap {
    rows: i32,
    rank: i32,
    status: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    part: u64,
    routes: u64,
    weights: u64,
    mix: u64,
    pre: u64,
    next: u64,
    wide: u64,
    hidden: u64,
    sums: u64,
    told: u64,
    tap: u64,
}
const _: () = assert!(size_of::<RawSixSettleTap>() == 136 && std::mem::offset_of!(RawSixSettleTap, tap) == 128);

impl SixSettleTap {
    pub const NAME: &'static str = "links_six_settle_tap";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(80), whole(32)])
    }

    /// So many bytes `told` has; none if the numbers make no size.
    pub fn told_bytes() -> Option<u64> {
        bytes(32, &[whole(60), whole(64)])
    }

    /// So many bytes `tap` has; none if the numbers make no size.
    pub fn tap_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(self.rows), 16)?;
        self.routes.map_or(Ok(()), |spot| spot.takes("routes", Self::routes_bytes(self.rows), 4))?;
        self.weights.map_or(Ok(()), |spot| spot.takes("weights", Self::weights_bytes(self.rows), 4))?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.next.takes("next", Self::next_bytes(), 256)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.told.takes("told", Self::told_bytes(), 32)?;
        self.tap.takes("tap", Self::tap_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            Some((Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes()))),
            Some((Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes()))),
            Some((Use::In, "part", self.part.first(Self::part_bytes(self.rows)))),
            self.routes.map(|spot| (Use::In, "routes", spot.first(Self::routes_bytes(self.rows)))),
            self.weights.map(|spot| (Use::In, "weights", spot.first(Self::weights_bytes(self.rows)))),
            Some((Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows)))),
            Some((Use::In, "pre", self.pre.first(Self::pre_bytes(self.rows)))),
            Some((Use::In, "next", self.next.first(Self::next_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Out, "sums", self.sums.first(Self::sums_bytes()))),
            Some((Use::InOut, "told", self.told.first(Self::told_bytes()))),
            Some((Use::Out, "tap", self.tap.first(Self::tap_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSixSettleTap> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSixSettleTap {
            rows: self.rows,
            rank: self.rank,
            status: ground.address(self.status)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            part: ground.address(self.part)?,
            routes: self.routes.map_or(Ok(0), |spot| ground.address(spot))?,
            weights: self.weights.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: ground.address(self.mix)?,
            pre: ground.address(self.pre)?,
            next: ground.address(self.next)?,
            wide: ground.address(self.wide)?,
            hidden: ground.address(self.hidden)?,
            sums: ground.address(self.sums)?,
            told: ground.address(self.told)?,
            tap: ground.address(self.tap)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.six_settle_tap)(&raw, queue) }, of.why)
    }
}

/// links_host_settle fused with state_tap of the updated streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostSettleTap {
    /// 1..=6
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub status: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [491520], at a multiple of 16
    pub mail3: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub part: Spot,
    /// read: half [rows * 6][5120], at a multiple of 4
    pub routes: Spot,
    /// read: f32 [rows][6], at a multiple of 4
    pub weights: Spot,
    /// read: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub next: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// written: f32 [6][80][32], at a multiple of 16
    pub sums: Spot,
    /// read and written: u32 [60][64], at a multiple of 32
    pub told: Spot,
    /// read: u32 [4], at a multiple of 16
    pub asked: Spot,
    /// read: u32 [22020096], at a multiple of 16
    pub reply: Spot,
    /// read: u32 [1], at a multiple of 4
    pub turn: Spot,
    /// 0..=39
    pub layer: i32,
    /// written: half [rows][5120], at a multiple of 16
    pub tap: Spot,
}

#[repr(C)]
pub(crate) struct RawHostSettleTap {
    rows: i32,
    rank: i32,
    status: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    part: u64,
    routes: u64,
    weights: u64,
    mix: u64,
    pre: u64,
    next: u64,
    wide: u64,
    hidden: u64,
    sums: u64,
    told: u64,
    asked: u64,
    reply: u64,
    turn: u64,
    layer: i32,
    tap: u64,
}
const _: () = assert!(size_of::<RawHostSettleTap>() == 168 && std::mem::offset_of!(RawHostSettleTap, tap) == 160);

impl HostSettleTap {
    pub const NAME: &'static str = "links_host_settle_tap";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(491520)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(80), whole(32)])
    }

    /// So many bytes `told` has; none if the numbers make no size.
    pub fn told_bytes() -> Option<u64> {
        bytes(32, &[whole(60), whole(64)])
    }

    /// So many bytes `asked` has; none if the numbers make no size.
    pub fn asked_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `reply` has; none if the numbers make no size.
    pub fn reply_bytes() -> Option<u64> {
        bytes(32, &[whole(22020096)])
    }

    /// So many bytes `turn` has; none if the numbers make no size.
    pub fn turn_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `tap` has; none if the numbers make no size.
    pub fn tap_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(self.rows), 16)?;
        self.routes.takes("routes", Self::routes_bytes(self.rows), 4)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.next.takes("next", Self::next_bytes(), 256)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.told.takes("told", Self::told_bytes(), 32)?;
        self.asked.takes("asked", Self::asked_bytes(), 16)?;
        self.reply.takes("reply", Self::reply_bytes(), 16)?;
        self.turn.takes("turn", Self::turn_bytes(), 4)?;
        range("layer", &[self.layer], 0..=39)?;
        self.tap.takes("tap", Self::tap_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes())),
            (Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes())),
            (Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes())),
            (Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes())),
            (Use::In, "part", self.part.first(Self::part_bytes(self.rows))),
            (Use::In, "routes", self.routes.first(Self::routes_bytes(self.rows))),
            (Use::In, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::In, "next", self.next.first(Self::next_bytes())),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::Out, "sums", self.sums.first(Self::sums_bytes())),
            (Use::InOut, "told", self.told.first(Self::told_bytes())),
            (Use::In, "asked", self.asked.first(Self::asked_bytes())),
            (Use::In, "reply", self.reply.first(Self::reply_bytes())),
            (Use::In, "turn", self.turn.first(Self::turn_bytes())),
            (Use::Out, "tap", self.tap.first(Self::tap_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawHostSettleTap> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawHostSettleTap {
            rows: self.rows,
            rank: self.rank,
            status: ground.address(self.status)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            part: ground.address(self.part)?,
            routes: ground.address(self.routes)?,
            weights: ground.address(self.weights)?,
            mix: ground.address(self.mix)?,
            pre: ground.address(self.pre)?,
            next: ground.address(self.next)?,
            wide: ground.address(self.wide)?,
            hidden: ground.address(self.hidden)?,
            sums: ground.address(self.sums)?,
            told: ground.address(self.told)?,
            asked: ground.address(self.asked)?,
            reply: ground.address(self.reply)?,
            turn: ground.address(self.turn)?,
            layer: self.layer,
            tap: ground.address(self.tap)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.host_settle_tap)(&raw, queue) }, of.why)
    }
}

/// Sum of the parts over four cards, the four streams, and the next half's normalized input, up to eight rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightSettle {
    /// 1..=8
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub status: Spot,
    /// read and written: u8 [655360], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [655360], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [655360], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [655360], at a multiple of 16
    pub mail3: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub part: Spot,
    /// read: half [rows * 6][5120], at a multiple of 4; may be missing
    pub routes: Option<Spot>,
    /// read: f32 [rows][6], at a multiple of 4; may be missing
    pub weights: Option<Spot>,
    /// read: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub next: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// written: f32 [8][80][32], at a multiple of 16
    pub sums: Spot,
    /// read and written: u32 [80][64], at a multiple of 32
    pub told: Spot,
}

#[repr(C)]
pub(crate) struct RawEightSettle {
    rows: i32,
    rank: i32,
    status: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    part: u64,
    routes: u64,
    weights: u64,
    mix: u64,
    pre: u64,
    next: u64,
    wide: u64,
    hidden: u64,
    sums: u64,
    told: u64,
}
const _: () = assert!(size_of::<RawEightSettle>() == 128 && std::mem::offset_of!(RawEightSettle, told) == 120);

impl EightSettle {
    pub const NAME: &'static str = "links_eight_settle";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(655360)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(655360)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(655360)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(655360)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(80), whole(32)])
    }

    /// So many bytes `told` has; none if the numbers make no size.
    pub fn told_bytes() -> Option<u64> {
        bytes(32, &[whole(80), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(self.rows), 16)?;
        self.routes.map_or(Ok(()), |spot| spot.takes("routes", Self::routes_bytes(self.rows), 4))?;
        self.weights.map_or(Ok(()), |spot| spot.takes("weights", Self::weights_bytes(self.rows), 4))?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.next.takes("next", Self::next_bytes(), 256)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.told.takes("told", Self::told_bytes(), 32)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            Some((Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes()))),
            Some((Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes()))),
            Some((Use::In, "part", self.part.first(Self::part_bytes(self.rows)))),
            self.routes.map(|spot| (Use::In, "routes", spot.first(Self::routes_bytes(self.rows)))),
            self.weights.map(|spot| (Use::In, "weights", spot.first(Self::weights_bytes(self.rows)))),
            Some((Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows)))),
            Some((Use::In, "pre", self.pre.first(Self::pre_bytes(self.rows)))),
            Some((Use::In, "next", self.next.first(Self::next_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Out, "sums", self.sums.first(Self::sums_bytes()))),
            Some((Use::InOut, "told", self.told.first(Self::told_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightSettle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightSettle {
            rows: self.rows,
            rank: self.rank,
            status: ground.address(self.status)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            part: ground.address(self.part)?,
            routes: self.routes.map_or(Ok(0), |spot| ground.address(spot))?,
            weights: self.weights.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: ground.address(self.mix)?,
            pre: ground.address(self.pre)?,
            next: ground.address(self.next)?,
            wide: ground.address(self.wide)?,
            hidden: ground.address(self.hidden)?,
            sums: ground.address(self.sums)?,
            told: ground.address(self.told)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_settle)(&raw, queue) }, of.why)
    }
}

/// links_eight_settle fused with state_tap of the updated streams, up to eight rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightSettleTap {
    /// 1..=8
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub status: Spot,
    /// read and written: u8 [655360], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [655360], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [655360], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [655360], at a multiple of 16
    pub mail3: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub part: Spot,
    /// read: half [rows * 6][5120], at a multiple of 4; may be missing
    pub routes: Option<Spot>,
    /// read: f32 [rows][6], at a multiple of 4; may be missing
    pub weights: Option<Spot>,
    /// read: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub next: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// written: f32 [8][80][32], at a multiple of 16
    pub sums: Spot,
    /// read and written: u32 [80][64], at a multiple of 32
    pub told: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub tap: Spot,
}

#[repr(C)]
pub(crate) struct RawEightSettleTap {
    rows: i32,
    rank: i32,
    status: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    part: u64,
    routes: u64,
    weights: u64,
    mix: u64,
    pre: u64,
    next: u64,
    wide: u64,
    hidden: u64,
    sums: u64,
    told: u64,
    tap: u64,
}
const _: () = assert!(size_of::<RawEightSettleTap>() == 136 && std::mem::offset_of!(RawEightSettleTap, tap) == 128);

impl EightSettleTap {
    pub const NAME: &'static str = "links_eight_settle_tap";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(655360)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(655360)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(655360)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(655360)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(80), whole(32)])
    }

    /// So many bytes `told` has; none if the numbers make no size.
    pub fn told_bytes() -> Option<u64> {
        bytes(32, &[whole(80), whole(64)])
    }

    /// So many bytes `tap` has; none if the numbers make no size.
    pub fn tap_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(self.rows), 16)?;
        self.routes.map_or(Ok(()), |spot| spot.takes("routes", Self::routes_bytes(self.rows), 4))?;
        self.weights.map_or(Ok(()), |spot| spot.takes("weights", Self::weights_bytes(self.rows), 4))?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.next.takes("next", Self::next_bytes(), 256)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.told.takes("told", Self::told_bytes(), 32)?;
        self.tap.takes("tap", Self::tap_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            Some((Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes()))),
            Some((Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes()))),
            Some((Use::In, "part", self.part.first(Self::part_bytes(self.rows)))),
            self.routes.map(|spot| (Use::In, "routes", spot.first(Self::routes_bytes(self.rows)))),
            self.weights.map(|spot| (Use::In, "weights", spot.first(Self::weights_bytes(self.rows)))),
            Some((Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows)))),
            Some((Use::In, "pre", self.pre.first(Self::pre_bytes(self.rows)))),
            Some((Use::In, "next", self.next.first(Self::next_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Out, "sums", self.sums.first(Self::sums_bytes()))),
            Some((Use::InOut, "told", self.told.first(Self::told_bytes()))),
            Some((Use::Out, "tap", self.tap.first(Self::tap_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightSettleTap> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightSettleTap {
            rows: self.rows,
            rank: self.rank,
            status: ground.address(self.status)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            part: ground.address(self.part)?,
            routes: self.routes.map_or(Ok(0), |spot| ground.address(spot))?,
            weights: self.weights.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: ground.address(self.mix)?,
            pre: ground.address(self.pre)?,
            next: ground.address(self.next)?,
            wide: ground.address(self.wide)?,
            hidden: ground.address(self.hidden)?,
            sums: ground.address(self.sums)?,
            told: ground.address(self.told)?,
            tap: ground.address(self.tap)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_settle_tap)(&raw, queue) }, of.why)
    }
}

/// Four cards' quarters of the Engram's five vectors side by side, up to eight rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightGather {
    /// 1..=8
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub status: Spot,
    /// read and written: u8 [819456], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [819456], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [819456], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [819456], at a multiple of 16
    pub mail3: Spot,
    /// read: half [rows][6400], at a multiple of 16
    pub part: Spot,
    /// written: half [rows][25600], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawEightGather {
    rows: i32,
    rank: i32,
    status: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    part: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawEightGather>() == 64 && std::mem::offset_of!(RawEightGather, output) == 56);

impl EightGather {
    pub const NAME: &'static str = "links_eight_gather";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(819456)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(819456)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(819456)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(819456)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6400)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(25600)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes())),
            (Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes())),
            (Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes())),
            (Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes())),
            (Use::In, "part", self.part.first(Self::part_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightGather> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightGather {
            rows: self.rows,
            rank: self.rank,
            status: ground.address(self.status)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            part: ground.address(self.part)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_gather)(&raw, queue) }, of.why)
    }
}

/// Project the local head columns and post FP32 contributions without rounding
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenOut {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][4096 / cards], at a multiple of 16
    pub input: Spot,
    /// read: half [2048][4096], at a multiple of 16
    pub matrix: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenOut {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    input: u64,
    matrix: u64,
}
const _: () = assert!(size_of::<RawQwenOut>() == 80 && std::mem::offset_of!(RawQwenOut, matrix) == 72);

impl QwenOut {
    pub const NAME: &'static str = "links_qwen_out";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(4096), whole(cards))])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(4096)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=4096)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.cards), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.cards)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenOut> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenOut {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_out)(&raw, queue) }, of.why)
    }
}

/// Read a checked X/P question or answer through a mapped host slot
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shuttle {
    pub send: bool,
    /// 0..=11
    pub rank: i32,
    /// 0..=11
    pub peer: i32,
    /// 1..=1024
    pub tag: i32,
    /// 4..=10475520
    pub length: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read and written: u8 [16], at a multiple of 16
    pub status: Spot,
    /// read and written: u8 [64 + length], at a multiple of 16
    pub rail: Spot,
    /// work space: u32 [(up(length, 4096) / 4096) + 256], at a multiple of 4
    pub checks: Spot,
    /// read: u8 [length], at a multiple of 16; may be missing
    pub input: Option<Spot>,
    /// written: u8 [length], at a multiple of 16; may be missing
    pub output: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawShuttle {
    send: i32,
    rank: i32,
    peer: i32,
    tag: i32,
    length: i32,
    meta: u64,
    status: u64,
    rail: u64,
    checks: u64,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawShuttle>() == 72 && std::mem::offset_of!(RawShuttle, output) == 64);

impl Shuttle {
    pub const NAME: &'static str = "links_shuttle";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(16)])
    }

    /// So many bytes `rail` has; none if the numbers make no size.
    pub fn rail_bytes(length: i32) -> Option<u64> {
        bytes(8, &[plus(whole(64), whole(length))])
    }

    /// So many bytes `checks` has; none if the numbers make no size.
    pub fn checks_bytes(length: i32) -> Option<u64> {
        bytes(32, &[plus(over(up(whole(length), whole(4096)), whole(4096)), whole(256))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(length: i32) -> Option<u64> {
        bytes(8, &[whole(length)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(length: i32) -> Option<u64> {
        bytes(8, &[whole(length)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=11)?;
        range("peer", &[self.peer], 0..=11)?;
        range("tag", &[self.tag], 1..=1024)?;
        range("length", &[self.length], 4..=10475520)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.rail.takes("rail", Self::rail_bytes(self.length), 16)?;
        self.checks.takes("checks", Self::checks_bytes(self.length), 4)?;
        self.input.map_or(Ok(()), |spot| spot.takes("input", Self::input_bytes(self.length), 16))?;
        self.output.map_or(Ok(()), |spot| spot.takes("output", Self::output_bytes(self.length), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "rail", self.rail.first(Self::rail_bytes(self.length)))),
            Some((Use::Work, "checks", self.checks.first(Self::checks_bytes(self.length)))),
            self.input.map(|spot| (Use::In, "input", spot.first(Self::input_bytes(self.length)))),
            self.output.map(|spot| (Use::Out, "output", spot.first(Self::output_bytes(self.length)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawShuttle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawShuttle {
            send: i32::from(self.send),
            rank: self.rank,
            peer: self.peer,
            tag: self.tag,
            length: self.length,
            meta: ground.address(self.meta)?,
            status: ground.address(self.status)?,
            rail: ground.address(self.rail)?,
            checks: ground.address(self.checks)?,
            input: self.input.map_or(Ok(0), |spot| ground.address(spot))?,
            output: self.output.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.shuttle)(&raw, queue) }, of.why)
    }
}

/// Post each attention contribution to the card mixing its row
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongOut {
    /// 0..=3
    pub rank: i32,
    /// 2..=2
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1024..=4096
    pub rows: i32,
    /// read: half [rows][4096 / cards], at a multiple of 16
    pub input: Spot,
    /// read: half [2048][4096], at a multiple of 16
    pub matrix: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLongOut {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    input: u64,
    matrix: u64,
}
const _: () = assert!(size_of::<RawQwenLongOut>() == 80 && std::mem::offset_of!(RawQwenLongOut, matrix) == 72);

impl QwenLongOut {
    pub const NAME: &'static str = "links_qwen_long_out";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(4096), whole(cards))])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(4096)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=2)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1024..=4096)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.cards), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.cards)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongOut> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongOut {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_out)(&raw, queue) }, of.why)
    }
}

/// Post each combined expert contribution to the card mixing its row
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongSend {
    /// 0..=3
    pub rank: i32,
    /// 2..=2
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1024..=4096
    pub rows: i32,
    /// read: f32 [rows][2048], at a multiple of 4
    pub routed: Spot,
    /// read: half [rows][512 / cards], at a multiple of 16
    pub middle: Spot,
    /// read: f32 [rows], at a multiple of 4
    pub gain: Spot,
    /// read: half [2048][512], at a multiple of 16
    pub down: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLongSend {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    routed: u64,
    middle: u64,
    gain: u64,
    down: u64,
}
const _: () = assert!(size_of::<RawQwenLongSend>() == 96 && std::mem::offset_of!(RawQwenLongSend, down) == 88);

impl QwenLongSend {
    pub const NAME: &'static str = "links_qwen_long_send";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `routed` has; none if the numbers make no size.
    pub fn routed_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(512), whole(cards))])
    }

    /// So many bytes `gain` has; none if the numbers make no size.
    pub fn gain_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=2)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1024..=4096)?;
        self.routed.takes("routed", Self::routed_bytes(self.rows), 4)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows, self.cards), 16)?;
        self.gain.takes("gain", Self::gain_bytes(self.rows), 4)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "routed", self.routed.first(Self::routed_bytes(self.rows)))),
            Some((Use::In, "middle", self.middle.first(Self::middle_bytes(self.rows, self.cards)))),
            Some((Use::In, "gain", self.gain.first(Self::gain_bytes(self.rows)))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongSend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongSend {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            routed: ground.address(self.routed)?,
            middle: ground.address(self.middle)?,
            gain: ground.address(self.gain)?,
            down: ground.address(self.down)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_send)(&raw, queue) }, of.why)
    }
}

/// Share the mixed FP16 rows with all other ranks in rank order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongGather {
    /// 0..=3
    pub rank: i32,
    /// 2..=2
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1024..=4096
    pub rows: i32,
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub peer0: Spot,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub peer1: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub peer2: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawQwenLongGather {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    hidden: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
}
const _: () = assert!(size_of::<RawQwenLongGather>() == 96 && std::mem::offset_of!(RawQwenLongGather, peer2) == 88);

impl QwenLongGather {
    pub const NAME: &'static str = "links_qwen_long_gather";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `peer0` has; none if the numbers make no size.
    pub fn peer0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `peer1` has; none if the numbers make no size.
    pub fn peer1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `peer2` has; none if the numbers make no size.
    pub fn peer2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=2)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1024..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.peer0.takes("peer0", Self::peer0_bytes(self.rows), 16)?;
        self.peer1.map_or(Ok(()), |spot| spot.takes("peer1", Self::peer1_bytes(self.rows), 16))?;
        self.peer2.map_or(Ok(()), |spot| spot.takes("peer2", Self::peer2_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Out, "peer0", self.peer0.first(Self::peer0_bytes(self.rows)))),
            self.peer1.map(|spot| (Use::Out, "peer1", spot.first(Self::peer1_bytes(self.rows)))),
            self.peer2.map(|spot| (Use::Out, "peer2", spot.first(Self::peer2_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongGather> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongGather {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            peer0: ground.address(self.peer0)?,
            peer1: self.peer1.map_or(Ok(0), |spot| ground.address(spot))?,
            peer2: self.peer2.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_gather)(&raw, queue) }, of.why)
    }
}

/// Sum each owned stripe in rank order after all senders finish
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongReduce {
    /// 0..=3
    pub rank: i32,
    /// 2..=2
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1024..=4096
    pub rows: i32,
    /// 254..=2048
    pub owned: i32,
    /// written: half [owned][2048], at a multiple of 16
    pub result: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLongReduce {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    owned: i32,
    result: u64,
}
const _: () = assert!(size_of::<RawQwenLongReduce>() == 72 && std::mem::offset_of!(RawQwenLongReduce, result) == 64);

impl QwenLongReduce {
    pub const NAME: &'static str = "links_qwen_long_reduce";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `result` has; none if the numbers make no size.
    pub fn result_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=2)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1024..=4096)?;
        range("owned", &[self.owned], 254..=2048)?;
        self.result.takes("result", Self::result_bytes(self.owned), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::Out, "result", self.result.first(Self::result_bytes(self.owned)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongReduce> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongReduce {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            owned: self.owned,
            result: ground.address(self.result)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_reduce)(&raw, queue) }, of.why)
    }
}

/// Hand every row's card this card's share of an output projection, as halves
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenShareHeads {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 64..=4096
    pub rows: i32,
    /// 16..=1024
    pub stripe: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: half [cards][stripe][2048], at a multiple of 16
    pub share0: Spot,
    /// read and written: half [cards][stripe][2048], at a multiple of 16
    pub share1: Spot,
    /// read and written: half [cards][stripe][2048], at a multiple of 16
    pub share2: Spot,
    /// read and written: half [cards][stripe][2048], at a multiple of 16
    pub share3: Spot,
    /// read: half [rows][4096 / cards], at a multiple of 16
    pub input: Spot,
    /// read: half [2048][4096], at a multiple of 16
    pub matrix: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenShareHeads {
    rank: i32,
    cards: i32,
    rows: i32,
    stripe: i32,
    state: u64,
    share0: u64,
    share1: u64,
    share2: u64,
    share3: u64,
    input: u64,
    matrix: u64,
}
const _: () = assert!(size_of::<RawQwenShareHeads>() == 72 && std::mem::offset_of!(RawQwenShareHeads, matrix) == 64);

impl QwenShareHeads {
    pub const NAME: &'static str = "links_qwen_share_heads";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `share0` has; none if the numbers make no size.
    pub fn share0_bytes(cards: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(stripe), whole(2048)])
    }

    /// So many bytes `share1` has; none if the numbers make no size.
    pub fn share1_bytes(cards: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(stripe), whole(2048)])
    }

    /// So many bytes `share2` has; none if the numbers make no size.
    pub fn share2_bytes(cards: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(stripe), whole(2048)])
    }

    /// So many bytes `share3` has; none if the numbers make no size.
    pub fn share3_bytes(cards: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(stripe), whole(2048)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(4096), whole(cards))])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(4096)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("rows", &[self.rows], 64..=4096)?;
        range("stripe", &[self.stripe], 16..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.share0.takes("share0", Self::share0_bytes(self.cards, self.stripe), 16)?;
        self.share1.takes("share1", Self::share1_bytes(self.cards, self.stripe), 16)?;
        self.share2.takes("share2", Self::share2_bytes(self.cards, self.stripe), 16)?;
        self.share3.takes("share3", Self::share3_bytes(self.cards, self.stripe), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.cards), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "share0", self.share0.first(Self::share0_bytes(self.cards, self.stripe))),
            (Use::InOut, "share1", self.share1.first(Self::share1_bytes(self.cards, self.stripe))),
            (Use::InOut, "share2", self.share2.first(Self::share2_bytes(self.cards, self.stripe))),
            (Use::InOut, "share3", self.share3.first(Self::share3_bytes(self.cards, self.stripe))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.cards))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenShareHeads> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenShareHeads {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            stripe: self.stripe,
            state: ground.address(self.state)?,
            share0: ground.address(self.share0)?,
            share1: ground.address(self.share1)?,
            share2: ground.address(self.share2)?,
            share3: ground.address(self.share3)?,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_share_heads)(&raw, queue) }, of.why)
    }
}

/// Multiply this card's rows of what four cards' heads made, all of it, with the whole output projection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenOwnHeads {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 2048..=4096
    pub rows: i32,
    /// 512..=1024
    pub stripe: i32,
    /// 509..=1024
    pub owned: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail3: Spot,
    /// read: half [stripe][4096], at a multiple of 16
    pub inner: Spot,
    /// read: half [2048][4096], at a multiple of 16
    pub matrix: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub share: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenOwnHeads {
    rank: i32,
    cards: i32,
    rows: i32,
    stripe: i32,
    owned: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    inner: u64,
    matrix: u64,
    share: u64,
}
const _: () = assert!(size_of::<RawQwenOwnHeads>() == 88 && std::mem::offset_of!(RawQwenOwnHeads, share) == 80);

impl QwenOwnHeads {
    pub const NAME: &'static str = "links_qwen_own_heads";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `inner` has; none if the numbers make no size.
    pub fn inner_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(stripe), whole(4096)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(4096)])
    }

    /// So many bytes `share` has; none if the numbers make no size.
    pub fn share_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("rows", &[self.rows], 2048..=4096)?;
        range("stripe", &[self.stripe], 512..=1024)?;
        range("owned", &[self.owned], 509..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.inner.takes("inner", Self::inner_bytes(self.stripe), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.share.takes("share", Self::share_bytes(self.owned), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes())),
            (Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes())),
            (Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes())),
            (Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes())),
            (Use::In, "inner", self.inner.first(Self::inner_bytes(self.stripe))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "share", self.share.first(Self::share_bytes(self.owned))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenOwnHeads> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenOwnHeads {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            stripe: self.stripe,
            owned: self.owned,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            inner: ground.address(self.inner)?,
            matrix: ground.address(self.matrix)?,
            share: ground.address(self.share)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_own_heads)(&raw, queue) }, of.why)
    }
}

/// Hand every row's card this card's share of the experts, the shared one with it, as halves
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenShareExperts {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 64..=4096
    pub rows: i32,
    /// 16..=1024
    pub stripe: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: half [cards][stripe][2048], at a multiple of 16
    pub share0: Spot,
    /// read and written: half [cards][stripe][2048], at a multiple of 16
    pub share1: Spot,
    /// read and written: half [cards][stripe][2048], at a multiple of 16
    pub share2: Spot,
    /// read and written: half [cards][stripe][2048], at a multiple of 16
    pub share3: Spot,
    /// read: half [rows][8][2048], at a multiple of 16. of experts qwen_rows
    pub parts: Spot,
    /// read: half [rows][512 / cards], at a multiple of 16
    pub middle: Spot,
    /// read: f32 [rows], at a multiple of 4
    pub gain: Spot,
    /// read: half [2048][512], at a multiple of 16
    pub down: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenShareExperts {
    rank: i32,
    cards: i32,
    rows: i32,
    stripe: i32,
    state: u64,
    share0: u64,
    share1: u64,
    share2: u64,
    share3: u64,
    parts: u64,
    middle: u64,
    gain: u64,
    down: u64,
}
const _: () = assert!(size_of::<RawQwenShareExperts>() == 88 && std::mem::offset_of!(RawQwenShareExperts, down) == 80);

impl QwenShareExperts {
    pub const NAME: &'static str = "links_qwen_share_experts";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `share0` has; none if the numbers make no size.
    pub fn share0_bytes(cards: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(stripe), whole(2048)])
    }

    /// So many bytes `share1` has; none if the numbers make no size.
    pub fn share1_bytes(cards: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(stripe), whole(2048)])
    }

    /// So many bytes `share2` has; none if the numbers make no size.
    pub fn share2_bytes(cards: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(stripe), whole(2048)])
    }

    /// So many bytes `share3` has; none if the numbers make no size.
    pub fn share3_bytes(cards: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(cards), whole(stripe), whole(2048)])
    }

    /// So many bytes `parts` has; none if the numbers make no size.
    pub fn parts_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(2048)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(512), whole(cards))])
    }

    /// So many bytes `gain` has; none if the numbers make no size.
    pub fn gain_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("rows", &[self.rows], 64..=4096)?;
        range("stripe", &[self.stripe], 16..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.share0.takes("share0", Self::share0_bytes(self.cards, self.stripe), 16)?;
        self.share1.takes("share1", Self::share1_bytes(self.cards, self.stripe), 16)?;
        self.share2.takes("share2", Self::share2_bytes(self.cards, self.stripe), 16)?;
        self.share3.takes("share3", Self::share3_bytes(self.cards, self.stripe), 16)?;
        self.parts.takes("parts", Self::parts_bytes(self.rows), 16)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows, self.cards), 16)?;
        self.gain.takes("gain", Self::gain_bytes(self.rows), 4)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "share0", self.share0.first(Self::share0_bytes(self.cards, self.stripe))),
            (Use::InOut, "share1", self.share1.first(Self::share1_bytes(self.cards, self.stripe))),
            (Use::InOut, "share2", self.share2.first(Self::share2_bytes(self.cards, self.stripe))),
            (Use::InOut, "share3", self.share3.first(Self::share3_bytes(self.cards, self.stripe))),
            (Use::In, "parts", self.parts.first(Self::parts_bytes(self.rows))),
            (Use::In, "middle", self.middle.first(Self::middle_bytes(self.rows, self.cards))),
            (Use::In, "gain", self.gain.first(Self::gain_bytes(self.rows))),
            (Use::In, "down", self.down.first(Self::down_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenShareExperts> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenShareExperts {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            stripe: self.stripe,
            state: ground.address(self.state)?,
            share0: ground.address(self.share0)?,
            share1: ground.address(self.share1)?,
            share2: ground.address(self.share2)?,
            share3: ground.address(self.share3)?,
            parts: ground.address(self.parts)?,
            middle: ground.address(self.middle)?,
            gain: ground.address(self.gain)?,
            down: ground.address(self.down)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_share_experts)(&raw, queue) }, of.why)
    }
}

/// Add the four cards' shares, or the one that is the whole, to a card's own rows, read their four streams and hand the finished rows to all cards
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongMix {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 1..=4
    pub given: i32,
    /// 64..=4096
    pub rows: i32,
    /// 16..=1024
    pub stripe: i32,
    /// 14..=1024
    pub owned: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail3: Spot,
    /// read: half [given][stripe][2048], at a multiple of 16
    pub share: Spot,
    /// read and written: half [owned][4][2048], at a multiple of 16. a sixteenth of the streams
    pub slim: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub norm: Spot,
    /// read: half [256][8192], at a multiple of 16
    pub down: Spot,
    /// read: half [8192][256], at a multiple of 16
    pub up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub block: Option<Spot>,
    /// read and written: f32 [owned][4], at a multiple of 4
    pub gains: Spot,
    /// work space: f32 [owned][8192 + 256], at a multiple of 16
    pub scratch: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub hidden: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub peer0: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub peer1: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub peer2: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLongMix {
    rank: i32,
    cards: i32,
    given: i32,
    rows: i32,
    stripe: i32,
    owned: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    share: u64,
    slim: u64,
    norm: u64,
    down: u64,
    up: u64,
    block: u64,
    gains: u64,
    scratch: u64,
    hidden: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
}
const _: () = assert!(size_of::<RawQwenLongMix>() == 160 && std::mem::offset_of!(RawQwenLongMix, peer2) == 152);

impl QwenLongMix {
    pub const NAME: &'static str = "links_qwen_long_mix";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `share` has; none if the numbers make no size.
    pub fn share_bytes(given: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(given), whole(stripe), whole(2048)])
    }

    /// So many bytes `slim` has; none if the numbers make no size.
    pub fn slim_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(4), whole(2048)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(8192)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(256)])
    }

    /// So many bytes `block` has; none if the numbers make no size.
    pub fn block_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8192)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), whole(4)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), plus(whole(8192), whole(256))])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// So many bytes `peer0` has; none if the numbers make no size.
    pub fn peer0_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// So many bytes `peer1` has; none if the numbers make no size.
    pub fn peer1_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// So many bytes `peer2` has; none if the numbers make no size.
    pub fn peer2_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("given", &[self.given], 1..=4)?;
        range("rows", &[self.rows], 64..=4096)?;
        range("stripe", &[self.stripe], 16..=1024)?;
        range("owned", &[self.owned], 14..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.share.takes("share", Self::share_bytes(self.given, self.stripe), 16)?;
        self.slim.takes("slim", Self::slim_bytes(self.owned), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.block.map_or(Ok(()), |spot| spot.takes("block", Self::block_bytes(), 16))?;
        self.gains.takes("gains", Self::gains_bytes(self.owned), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.owned), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.owned), 16)?;
        self.peer0.takes("peer0", Self::peer0_bytes(self.owned), 16)?;
        self.peer1.takes("peer1", Self::peer1_bytes(self.owned), 16)?;
        self.peer2.takes("peer2", Self::peer2_bytes(self.owned), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            Some((Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes()))),
            Some((Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes()))),
            Some((Use::In, "share", self.share.first(Self::share_bytes(self.given, self.stripe)))),
            Some((Use::InOut, "slim", self.slim.first(Self::slim_bytes(self.owned)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            self.block.map(|spot| (Use::In, "block", spot.first(Self::block_bytes()))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.owned)))),
            Some((Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.owned)))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.owned)))),
            Some((Use::Out, "peer0", self.peer0.first(Self::peer0_bytes(self.owned)))),
            Some((Use::Out, "peer1", self.peer1.first(Self::peer1_bytes(self.owned)))),
            Some((Use::Out, "peer2", self.peer2.first(Self::peer2_bytes(self.owned)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongMix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongMix {
            rank: self.rank,
            cards: self.cards,
            given: self.given,
            rows: self.rows,
            stripe: self.stripe,
            owned: self.owned,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            share: ground.address(self.share)?,
            slim: ground.address(self.slim)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            block: self.block.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: ground.address(self.gains)?,
            scratch: ground.address(self.scratch)?,
            hidden: ground.address(self.hidden)?,
            peer0: ground.address(self.peer0)?,
            peer1: ground.address(self.peer1)?,
            peer2: ground.address(self.peer2)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_mix)(&raw, queue) }, of.why)
    }
}

/// The same beside the first layer, whose programs work on the streams in FP32
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenFirstMix {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 1..=4
    pub given: i32,
    /// 64..=4096
    pub rows: i32,
    /// 16..=1024
    pub stripe: i32,
    /// 14..=1024
    pub owned: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail3: Spot,
    /// read: half [given][stripe][2048], at a multiple of 16
    pub share: Spot,
    /// read and written: f32 [owned][4][2048], at a multiple of 16
    pub wide: Spot,
    /// written: half [owned][4][2048], at a multiple of 16. a sixteenth of the streams, for qwen_long_mix
    pub slim: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub norm: Spot,
    /// read: half [256][8192], at a multiple of 16
    pub down: Spot,
    /// read: half [8192][256], at a multiple of 16
    pub up: Spot,
    /// read: half [4][8192], at a multiple of 16
    pub block: Spot,
    /// read and written: f32 [owned][4], at a multiple of 4
    pub gains: Spot,
    /// work space: f32 [owned][8192 + 256], at a multiple of 16
    pub scratch: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub hidden: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub peer0: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub peer1: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub peer2: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenFirstMix {
    rank: i32,
    cards: i32,
    given: i32,
    rows: i32,
    stripe: i32,
    owned: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    share: u64,
    wide: u64,
    slim: u64,
    norm: u64,
    down: u64,
    up: u64,
    block: u64,
    gains: u64,
    scratch: u64,
    hidden: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
}
const _: () = assert!(size_of::<RawQwenFirstMix>() == 168 && std::mem::offset_of!(RawQwenFirstMix, peer2) == 160);

impl QwenFirstMix {
    pub const NAME: &'static str = "links_qwen_first_mix";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(768)])
    }

    /// So many bytes `share` has; none if the numbers make no size.
    pub fn share_bytes(given: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(given), whole(stripe), whole(2048)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), whole(4), whole(2048)])
    }

    /// So many bytes `slim` has; none if the numbers make no size.
    pub fn slim_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(4), whole(2048)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(8192)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(256)])
    }

    /// So many bytes `block` has; none if the numbers make no size.
    pub fn block_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8192)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), whole(4)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), plus(whole(8192), whole(256))])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// So many bytes `peer0` has; none if the numbers make no size.
    pub fn peer0_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// So many bytes `peer1` has; none if the numbers make no size.
    pub fn peer1_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// So many bytes `peer2` has; none if the numbers make no size.
    pub fn peer2_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("given", &[self.given], 1..=4)?;
        range("rows", &[self.rows], 64..=4096)?;
        range("stripe", &[self.stripe], 16..=1024)?;
        range("owned", &[self.owned], 14..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.share.takes("share", Self::share_bytes(self.given, self.stripe), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.owned), 16)?;
        self.slim.takes("slim", Self::slim_bytes(self.owned), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.block.takes("block", Self::block_bytes(), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.owned), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.owned), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.owned), 16)?;
        self.peer0.takes("peer0", Self::peer0_bytes(self.owned), 16)?;
        self.peer1.takes("peer1", Self::peer1_bytes(self.owned), 16)?;
        self.peer2.takes("peer2", Self::peer2_bytes(self.owned), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes())),
            (Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes())),
            (Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes())),
            (Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes())),
            (Use::In, "share", self.share.first(Self::share_bytes(self.given, self.stripe))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.owned))),
            (Use::Out, "slim", self.slim.first(Self::slim_bytes(self.owned))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::In, "block", self.block.first(Self::block_bytes())),
            (Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.owned))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.owned))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.owned))),
            (Use::Out, "peer0", self.peer0.first(Self::peer0_bytes(self.owned))),
            (Use::Out, "peer1", self.peer1.first(Self::peer1_bytes(self.owned))),
            (Use::Out, "peer2", self.peer2.first(Self::peer2_bytes(self.owned))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenFirstMix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenFirstMix {
            rank: self.rank,
            cards: self.cards,
            given: self.given,
            rows: self.rows,
            stripe: self.stripe,
            owned: self.owned,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            share: ground.address(self.share)?,
            wide: ground.address(self.wide)?,
            slim: ground.address(self.slim)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            block: ground.address(self.block)?,
            gains: ground.address(self.gains)?,
            scratch: ground.address(self.scratch)?,
            hidden: ground.address(self.hidden)?,
            peer0: ground.address(self.peer0)?,
            peer1: ground.address(self.peer1)?,
            peer2: ground.address(self.peer2)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_first_mix)(&raw, queue) }, of.why)
    }
}

/// QPN8 on local recurrent heads with the two FP16 gates
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenDelta {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [12288][2080], at a multiple of 16
    pub matrix: Spot,
    /// read: half [64][2048], at a multiple of 16
    pub ba: Spot,
    /// written: half [rows][12352 / cards], at a multiple of 16
    pub projected: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenDelta {
    rank: i32,
    cards: i32,
    rows: i32,
    hidden: u64,
    matrix: u64,
    ba: u64,
    projected: u64,
}
const _: () = assert!(size_of::<RawQwenDelta>() == 48 && std::mem::offset_of!(RawQwenDelta, projected) == 40);

impl QwenDelta {
    pub const NAME: &'static str = "links_qwen_delta";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(12288), whole(2080)])
    }

    /// So many bytes `ba` has; none if the numbers make no size.
    pub fn ba_bytes() -> Option<u64> {
        bytes(16, &[whole(64), whole(2048)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(12352), whole(cards))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 1..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.ba.takes("ba", Self::ba_bytes(), 16)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "ba", self.ba.first(Self::ba_bytes())),
            (Use::Out, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenDelta> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenDelta {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            ba: ground.address(self.ba)?,
            projected: ground.address(self.projected)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_delta)(&raw, queue) }, of.why)
    }
}

/// QPN8 to local indexed heads, one KV pair and the replicated index
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenIndexed {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [9856][2080], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][(8192 / cards) + 1152], at a multiple of 16
    pub projected: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenIndexed {
    rank: i32,
    cards: i32,
    rows: i32,
    hidden: u64,
    matrix: u64,
    projected: u64,
}
const _: () = assert!(size_of::<RawQwenIndexed>() == 40 && std::mem::offset_of!(RawQwenIndexed, projected) == 32);

impl QwenIndexed {
    pub const NAME: &'static str = "links_qwen_indexed";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(9856), whole(2080)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), plus(over(whole(8192), whole(cards)), whole(1152))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 1..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenIndexed> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenIndexed {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            projected: ground.address(self.projected)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_indexed)(&raw, queue) }, of.why)
    }
}

/// Project the local head columns and post FP32 contributions without rounding
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPackedOut {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][4096 / cards], at a multiple of 16
    pub input: Spot,
    /// read: u8 [2048][4160], at a multiple of 16
    pub matrix: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPackedOut {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    input: u64,
    matrix: u64,
}
const _: () = assert!(size_of::<RawQwenPackedOut>() == 80 && std::mem::offset_of!(RawQwenPackedOut, matrix) == 72);

impl QwenPackedOut {
    pub const NAME: &'static str = "links_qwen_packed_out";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(4096), whole(cards))])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(2048), whole(4160)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=4096)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.cards), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.cards)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPackedOut> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPackedOut {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_packed_out)(&raw, queue) }, of.why)
    }
}

/// Compare the exact rescored shortlist winner of each rank
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPick {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=8
    pub rows: i32,
    /// read: f32 [rows], at a multiple of 4
    pub scores: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub local: Spot,
    /// written: i32 [rows], at a multiple of 4
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPick {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    scores: u64,
    local: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawQwenPick>() == 88 && std::mem::offset_of!(RawQwenPick, best) == 80);

impl QwenPick {
    pub const NAME: &'static str = "links_qwen_pick";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `local` has; none if the numbers make no size.
    pub fn local_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=8)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        self.local.takes("local", Self::local_bytes(self.rows), 4)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows)))),
            Some((Use::In, "local", self.local.first(Self::local_bytes(self.rows)))),
            Some((Use::Out, "best", self.best.first(Self::best_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPick> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPick {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            scores: ground.address(self.scores)?,
            local: ground.address(self.local)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_pick)(&raw, queue) }, of.why)
    }
}

/// Share hidden rows after all ranks have consumed the full lexical input
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLexicalGather {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=32768
    pub most: i32,
    /// 1024..=1024
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 512..=4096
    pub rows: i32,
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub peer0: Spot,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub peer1: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub peer2: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawQwenLexicalGather {
    rank: i32,
    cards: i32,
    most: i32,
    columns: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    hidden: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
}
const _: () = assert!(size_of::<RawQwenLexicalGather>() == 96 && std::mem::offset_of!(RawQwenLexicalGather, peer2) == 88);

impl QwenLexicalGather {
    pub const NAME: &'static str = "links_qwen_lexical_gather";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `peer0` has; none if the numbers make no size.
    pub fn peer0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `peer1` has; none if the numbers make no size.
    pub fn peer1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `peer2` has; none if the numbers make no size.
    pub fn peer2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=32768)?;
        range("columns", &[self.columns], 1024..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 512..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.peer0.takes("peer0", Self::peer0_bytes(self.rows), 16)?;
        self.peer1.map_or(Ok(()), |spot| spot.takes("peer1", Self::peer1_bytes(self.rows), 16))?;
        self.peer2.map_or(Ok(()), |spot| spot.takes("peer2", Self::peer2_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Out, "peer0", self.peer0.first(Self::peer0_bytes(self.rows)))),
            self.peer1.map(|spot| (Use::Out, "peer1", spot.first(Self::peer1_bytes(self.rows)))),
            self.peer2.map(|spot| (Use::Out, "peer2", spot.first(Self::peer2_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLexicalGather> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLexicalGather {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            columns: self.columns,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            peer0: ground.address(self.peer0)?,
            peer1: self.peer1.map_or(Ok(0), |spot| ground.address(spot))?,
            peer2: self.peer2.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_lexical_gather)(&raw, queue) }, of.why)
    }
}

/// Exchange Qwen4's sixteen best per vocabulary slice, lower ID wins ties
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenRank {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 1..=112
    pub rows: i32,
    /// read: half [rows][248320 / cards], at a multiple of 16
    pub logits: Spot,
    /// work space: u64 [rows][8][16], at a multiple of 8
    pub partial: Spot,
    /// written: i32 [rows][16], at a multiple of 4
    pub ids: Spot,
    /// written: f32 [rows][16], at a multiple of 4
    pub scores: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenRank {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    logits: u64,
    partial: u64,
    ids: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawQwenRank>() == 88 && std::mem::offset_of!(RawQwenRank, scores) == 80);

impl QwenRank {
    pub const NAME: &'static str = "links_qwen_rank";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(248320), whole(cards))])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows), whole(8), whole(16)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 1..=112)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows, self.cards), 16)?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 8)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "logits", self.logits.first(Self::logits_bytes(self.rows, self.cards)))),
            Some((Use::Work, "partial", self.partial.first(Self::partial_bytes(self.rows)))),
            Some((Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::Out, "scores", self.scores.first(Self::scores_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenRank> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenRank {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            logits: ground.address(self.logits)?,
            partial: ground.address(self.partial)?,
            ids: ground.address(self.ids)?,
            scores: ground.address(self.scores)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_rank)(&raw, queue) }, of.why)
    }
}

/// Project Qwen4 draft rows directly into the peer banks and gather ordered stripes
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenProject {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 2..=16
    pub rows: i32,
    /// 2048..=6144
    pub width: i32,
    /// 512..=6144
    pub columns: i32,
    /// 4..=160
    pub pieces: i32,
    /// 256..=3072
    pub stripe: i32,
    /// read: i32 [pieces], at a multiple of 4
    pub order: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][width], at a multiple of 16
    pub matrix: Spot,
    /// work space: half [rows][columns], at a multiple of 16
    pub local: Spot,
    /// written: half [pieces][stripe], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenProject {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    width: i32,
    columns: i32,
    pieces: i32,
    stripe: i32,
    order: u64,
    input: u64,
    matrix: u64,
    local: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenProject>() == 112 && std::mem::offset_of!(RawQwenProject, output) == 104);

impl QwenProject {
    pub const NAME: &'static str = "links_qwen_project";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `order` has; none if the numbers make no size.
    pub fn order_bytes(pieces: i32) -> Option<u64> {
        bytes(32, &[whole(pieces)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(width)])
    }

    /// So many bytes `local` has; none if the numbers make no size.
    pub fn local_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(pieces: i32, stripe: i32) -> Option<u64> {
        bytes(16, &[whole(pieces), whole(stripe)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 2..=16)?;
        range("width", &[self.width], 2048..=6144)?;
        range("columns", &[self.columns], 512..=6144)?;
        range("pieces", &[self.pieces], 4..=160)?;
        range("stripe", &[self.stripe], 256..=3072)?;
        self.order.takes("order", Self::order_bytes(self.pieces), 4)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.columns, self.width), 16)?;
        self.local.takes("local", Self::local_bytes(self.rows, self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.pieces, self.stripe), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "order", self.order.first(Self::order_bytes(self.pieces)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.columns, self.width)))),
            Some((Use::Work, "local", self.local.first(Self::local_bytes(self.rows, self.columns)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.pieces, self.stripe)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenProject> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenProject {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            pieces: self.pieces,
            stripe: self.stripe,
            order: ground.address(self.order)?,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            local: ground.address(self.local)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_project)(&raw, queue) }, of.why)
    }
}

/// Fold lag factors, queries and normalizations for a residual mix
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkMix {
    /// 1..=3
    pub asks: i32,
    /// read: f32 [4][4608], at a multiple of 4
    pub taps: Spot,
    /// read: f32 [asks][4608], at a multiple of 4
    pub query: Spot,
    /// read: f32 [asks][4608], at a multiple of 4
    pub gain: Spot,
    /// written: u8 [36864 * (2 + asks)], at a multiple of 16
    pub table: Spot,
}

#[repr(C)]
pub(crate) struct RawInkMix {
    asks: i32,
    taps: u64,
    query: u64,
    gain: u64,
    table: u64,
}
const _: () = assert!(size_of::<RawInkMix>() == 40 && std::mem::offset_of!(RawInkMix, table) == 32);

impl InkMix {
    pub const NAME: &'static str = "links_ink_mix";

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(4608)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(asks: i32) -> Option<u64> {
        bytes(32, &[whole(asks), whole(4608)])
    }

    /// So many bytes `gain` has; none if the numbers make no size.
    pub fn gain_bytes(asks: i32) -> Option<u64> {
        bytes(32, &[whole(asks), whole(4608)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(asks: i32) -> Option<u64> {
        bytes(8, &[times(whole(36864), plus(whole(2), whole(asks)))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("asks", &[self.asks], 1..=3)?;
        self.taps.takes("taps", Self::taps_bytes(), 4)?;
        self.query.takes("query", Self::query_bytes(self.asks), 4)?;
        self.gain.takes("gain", Self::gain_bytes(self.asks), 4)?;
        self.table.takes("table", Self::table_bytes(self.asks), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "taps", self.taps.first(Self::taps_bytes())),
            (Use::In, "query", self.query.first(Self::query_bytes(self.asks))),
            (Use::In, "gain", self.gain.first(Self::gain_bytes(self.asks))),
            (Use::Out, "table", self.table.first(Self::table_bytes(self.asks))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkMix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkMix {
            asks: self.asks,
            taps: ground.address(self.taps)?,
            query: ground.address(self.query)?,
            gain: ground.address(self.gain)?,
            table: ground.address(self.table)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_mix)(&raw, queue) }, of.why)
    }
}

/// Settle the four expert contributions at layer 16 and mix the next three inputs
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkExit16 {
    /// 0..=3
    pub card: i32,
    /// 1..=8
    pub slots: i32,
    /// 0..=34359738368
    pub slot_bytes: u64,
    /// 1..=5500000000
    pub limit: u64,
    /// read and written: i32 [16], at a multiple of 16
    pub head: Spot,
    /// read and written: half [4][8][4608], at a multiple of 16
    pub mail: Spot,
    /// read and written: half [8][4608], at a multiple of 16
    pub part: Spot,
    /// read: u8 [184320], at a multiple of 16
    pub table: Spot,
    /// read: half [3][4608], at a multiple of 16
    pub before: Spot,
    /// read and written: u8 [((slots - 1) * slot_bytes) + 294912], at a multiple of 16
    pub history: Spot,
    /// read and written: f32 [8][4608], at a multiple of 16
    pub partial: Spot,
    /// read: half [8][8][4608], at a multiple of 16
    pub blocks: Spot,
    /// read: f32 [3][8][8], at a multiple of 4
    pub scores: Spot,
    /// written: half [3][8][4608], at a multiple of 16
    pub x: Spot,
    /// written: half [8][4608], at a multiple of 16
    pub tap: Spot,
    /// read: u8 [110592], at a multiple of 16
    pub next_table: Spot,
    /// written: f32 [8][8], at a multiple of 4
    pub next_scores: Spot,
    /// read and written: u8 [166272], at a multiple of 16
    pub meet: Spot,
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawInkExit16 {
    card: i32,
    slots: i32,
    slot_bytes: u64,
    limit: u64,
    head: u64,
    mail: u64,
    part: u64,
    table: u64,
    before: u64,
    history: u64,
    partial: u64,
    blocks: u64,
    scores: u64,
    x: u64,
    tap: u64,
    next_table: u64,
    next_scores: u64,
    meet: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawInkExit16>() == 144 && std::mem::offset_of!(RawInkExit16, status) == 136);

impl InkExit16 {
    pub const NAME: &'static str = "links_ink_exit_16";

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8), whole(4608)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(4608)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(8, &[whole(184320)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(4608)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32, slot_bytes: u64) -> Option<u64> {
        bytes(8, &[plus(times(less(whole(slots), whole(1)), whole(slot_bytes)), whole(294912))])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(4608)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(8), whole(4608)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(3), whole(8), whole(8)])
    }

    /// So many bytes `x` has; none if the numbers make no size.
    pub fn x_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(8), whole(4608)])
    }

    /// So many bytes `tap` has; none if the numbers make no size.
    pub fn tap_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(4608)])
    }

    /// So many bytes `next_table` has; none if the numbers make no size.
    pub fn next_table_bytes() -> Option<u64> {
        bytes(8, &[whole(110592)])
    }

    /// So many bytes `next_scores` has; none if the numbers make no size.
    pub fn next_scores_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(8)])
    }

    /// So many bytes `meet` has; none if the numbers make no size.
    pub fn meet_bytes() -> Option<u64> {
        bytes(8, &[whole(166272)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("card", &[self.card], 0..=3)?;
        range("slots", &[self.slots], 1..=8)?;
        range("slot_bytes", &[self.slot_bytes], 0..=34359738368)?;
        range("limit", &[self.limit], 1..=5500000000)?;
        self.head.takes("head", Self::head_bytes(), 16)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(), 16)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.before.takes("before", Self::before_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots, self.slot_bytes), 16)?;
        self.partial.takes("partial", Self::partial_bytes(), 16)?;
        self.blocks.takes("blocks", Self::blocks_bytes(), 16)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.x.takes("x", Self::x_bytes(), 16)?;
        self.tap.takes("tap", Self::tap_bytes(), 16)?;
        self.next_table.takes("next_table", Self::next_table_bytes(), 16)?;
        self.next_scores.takes("next_scores", Self::next_scores_bytes(), 4)?;
        self.meet.takes("meet", Self::meet_bytes(), 16)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "head", self.head.first(Self::head_bytes())),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::InOut, "part", self.part.first(Self::part_bytes())),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::In, "before", self.before.first(Self::before_bytes())),
            (Use::InOut, "history", self.history.first(Self::history_bytes(self.slots, self.slot_bytes))),
            (Use::InOut, "partial", self.partial.first(Self::partial_bytes())),
            (Use::In, "blocks", self.blocks.first(Self::blocks_bytes())),
            (Use::In, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "x", self.x.first(Self::x_bytes())),
            (Use::Out, "tap", self.tap.first(Self::tap_bytes())),
            (Use::In, "next_table", self.next_table.first(Self::next_table_bytes())),
            (Use::Out, "next_scores", self.next_scores.first(Self::next_scores_bytes())),
            (Use::InOut, "meet", self.meet.first(Self::meet_bytes())),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkExit16> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkExit16 {
            card: self.card,
            slots: self.slots,
            slot_bytes: self.slot_bytes,
            limit: self.limit,
            head: ground.address(self.head)?,
            mail: ground.address(self.mail)?,
            part: ground.address(self.part)?,
            table: ground.address(self.table)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            partial: ground.address(self.partial)?,
            blocks: ground.address(self.blocks)?,
            scores: ground.address(self.scores)?,
            x: ground.address(self.x)?,
            tap: ground.address(self.tap)?,
            next_table: ground.address(self.next_table)?,
            next_scores: ground.address(self.next_scores)?,
            meet: ground.address(self.meet)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_exit_16)(&raw, queue) }, of.why)
    }
}

/// Settle the four expert contributions at layer 32 and mix the next local input
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkExit32 {
    /// 0..=3
    pub card: i32,
    /// 1..=8
    pub slots: i32,
    /// 0..=34359738368
    pub slot_bytes: u64,
    /// 1..=5500000000
    pub limit: u64,
    /// read and written: i32 [16], at a multiple of 16
    pub head: Spot,
    /// read and written: half [4][8][4608], at a multiple of 16
    pub mail: Spot,
    /// read and written: half [8][4608], at a multiple of 16
    pub part: Spot,
    /// read: u8 [110592], at a multiple of 16
    pub table: Spot,
    /// read: half [3][4608], at a multiple of 16
    pub before: Spot,
    /// read and written: u8 [((slots - 1) * slot_bytes) + 294912], at a multiple of 16
    pub history: Spot,
    /// read and written: f32 [8][4608], at a multiple of 16
    pub partial: Spot,
    /// read: half [8][8][4608], at a multiple of 16
    pub blocks: Spot,
    /// read: f32 [1][8][8], at a multiple of 4
    pub scores: Spot,
    /// written: half [1][8][4608], at a multiple of 16
    pub x: Spot,
    /// read: u8 [110592], at a multiple of 16
    pub next_table: Spot,
    /// written: f32 [8][8], at a multiple of 4
    pub next_scores: Spot,
    /// read and written: u8 [166272], at a multiple of 16
    pub meet: Spot,
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawInkExit32 {
    card: i32,
    slots: i32,
    slot_bytes: u64,
    limit: u64,
    head: u64,
    mail: u64,
    part: u64,
    table: u64,
    before: u64,
    history: u64,
    partial: u64,
    blocks: u64,
    scores: u64,
    x: u64,
    next_table: u64,
    next_scores: u64,
    meet: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawInkExit32>() == 136 && std::mem::offset_of!(RawInkExit32, status) == 128);

impl InkExit32 {
    pub const NAME: &'static str = "links_ink_exit_32";

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8), whole(4608)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(4608)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(8, &[whole(110592)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(4608)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32, slot_bytes: u64) -> Option<u64> {
        bytes(8, &[plus(times(less(whole(slots), whole(1)), whole(slot_bytes)), whole(294912))])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(4608)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(8), whole(4608)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(1), whole(8), whole(8)])
    }

    /// So many bytes `x` has; none if the numbers make no size.
    pub fn x_bytes() -> Option<u64> {
        bytes(16, &[whole(1), whole(8), whole(4608)])
    }

    /// So many bytes `next_table` has; none if the numbers make no size.
    pub fn next_table_bytes() -> Option<u64> {
        bytes(8, &[whole(110592)])
    }

    /// So many bytes `next_scores` has; none if the numbers make no size.
    pub fn next_scores_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(8)])
    }

    /// So many bytes `meet` has; none if the numbers make no size.
    pub fn meet_bytes() -> Option<u64> {
        bytes(8, &[whole(166272)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("card", &[self.card], 0..=3)?;
        range("slots", &[self.slots], 1..=8)?;
        range("slot_bytes", &[self.slot_bytes], 0..=34359738368)?;
        range("limit", &[self.limit], 1..=5500000000)?;
        self.head.takes("head", Self::head_bytes(), 16)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(), 16)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.before.takes("before", Self::before_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots, self.slot_bytes), 16)?;
        self.partial.takes("partial", Self::partial_bytes(), 16)?;
        self.blocks.takes("blocks", Self::blocks_bytes(), 16)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.x.takes("x", Self::x_bytes(), 16)?;
        self.next_table.takes("next_table", Self::next_table_bytes(), 16)?;
        self.next_scores.takes("next_scores", Self::next_scores_bytes(), 4)?;
        self.meet.takes("meet", Self::meet_bytes(), 16)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "head", self.head.first(Self::head_bytes())),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::InOut, "part", self.part.first(Self::part_bytes())),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::In, "before", self.before.first(Self::before_bytes())),
            (Use::InOut, "history", self.history.first(Self::history_bytes(self.slots, self.slot_bytes))),
            (Use::InOut, "partial", self.partial.first(Self::partial_bytes())),
            (Use::In, "blocks", self.blocks.first(Self::blocks_bytes())),
            (Use::In, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "x", self.x.first(Self::x_bytes())),
            (Use::In, "next_table", self.next_table.first(Self::next_table_bytes())),
            (Use::Out, "next_scores", self.next_scores.first(Self::next_scores_bytes())),
            (Use::InOut, "meet", self.meet.first(Self::meet_bytes())),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkExit32> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkExit32 {
            card: self.card,
            slots: self.slots,
            slot_bytes: self.slot_bytes,
            limit: self.limit,
            head: ground.address(self.head)?,
            mail: ground.address(self.mail)?,
            part: ground.address(self.part)?,
            table: ground.address(self.table)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            partial: ground.address(self.partial)?,
            blocks: ground.address(self.blocks)?,
            scores: ground.address(self.scores)?,
            x: ground.address(self.x)?,
            next_table: ground.address(self.next_table)?,
            next_scores: ground.address(self.next_scores)?,
            meet: ground.address(self.meet)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_exit_32)(&raw, queue) }, of.why)
    }
}

/// Settle the four expert contributions at layer 47 and mix the next head input
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkExit47 {
    /// 0..=3
    pub card: i32,
    /// 1..=8
    pub slots: i32,
    /// 0..=34359738368
    pub slot_bytes: u64,
    /// 1..=5500000000
    pub limit: u64,
    /// read and written: i32 [16], at a multiple of 16
    pub head: Spot,
    /// read and written: half [4][8][4608], at a multiple of 16
    pub mail: Spot,
    /// read and written: half [8][4608], at a multiple of 16
    pub part: Spot,
    /// read: u8 [110592], at a multiple of 16
    pub table: Spot,
    /// read: half [3][4608], at a multiple of 16
    pub before: Spot,
    /// read and written: u8 [((slots - 1) * slot_bytes) + 294912], at a multiple of 16
    pub history: Spot,
    /// read and written: f32 [8][4608], at a multiple of 16
    pub partial: Spot,
    /// read: half [8][8][4608], at a multiple of 16
    pub blocks: Spot,
    /// read: f32 [1][8][8], at a multiple of 4
    pub scores: Spot,
    /// written: half [1][8][4608], at a multiple of 16
    pub x: Spot,
    /// read and written: u8 [166272], at a multiple of 16
    pub meet: Spot,
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawInkExit47 {
    card: i32,
    slots: i32,
    slot_bytes: u64,
    limit: u64,
    head: u64,
    mail: u64,
    part: u64,
    table: u64,
    before: u64,
    history: u64,
    partial: u64,
    blocks: u64,
    scores: u64,
    x: u64,
    meet: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawInkExit47>() == 120 && std::mem::offset_of!(RawInkExit47, status) == 112);

impl InkExit47 {
    pub const NAME: &'static str = "links_ink_exit_47";

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8), whole(4608)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(4608)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(8, &[whole(110592)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(4608)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32, slot_bytes: u64) -> Option<u64> {
        bytes(8, &[plus(times(less(whole(slots), whole(1)), whole(slot_bytes)), whole(294912))])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(4608)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(8), whole(4608)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(1), whole(8), whole(8)])
    }

    /// So many bytes `x` has; none if the numbers make no size.
    pub fn x_bytes() -> Option<u64> {
        bytes(16, &[whole(1), whole(8), whole(4608)])
    }

    /// So many bytes `meet` has; none if the numbers make no size.
    pub fn meet_bytes() -> Option<u64> {
        bytes(8, &[whole(166272)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("card", &[self.card], 0..=3)?;
        range("slots", &[self.slots], 1..=8)?;
        range("slot_bytes", &[self.slot_bytes], 0..=34359738368)?;
        range("limit", &[self.limit], 1..=5500000000)?;
        self.head.takes("head", Self::head_bytes(), 16)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.part.takes("part", Self::part_bytes(), 16)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.before.takes("before", Self::before_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots, self.slot_bytes), 16)?;
        self.partial.takes("partial", Self::partial_bytes(), 16)?;
        self.blocks.takes("blocks", Self::blocks_bytes(), 16)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.x.takes("x", Self::x_bytes(), 16)?;
        self.meet.takes("meet", Self::meet_bytes(), 16)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "head", self.head.first(Self::head_bytes())),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::InOut, "part", self.part.first(Self::part_bytes())),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::In, "before", self.before.first(Self::before_bytes())),
            (Use::InOut, "history", self.history.first(Self::history_bytes(self.slots, self.slot_bytes))),
            (Use::InOut, "partial", self.partial.first(Self::partial_bytes())),
            (Use::In, "blocks", self.blocks.first(Self::blocks_bytes())),
            (Use::In, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "x", self.x.first(Self::x_bytes())),
            (Use::InOut, "meet", self.meet.first(Self::meet_bytes())),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkExit47> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkExit47 {
            card: self.card,
            slots: self.slots,
            slot_bytes: self.slot_bytes,
            limit: self.limit,
            head: ground.address(self.head)?,
            mail: ground.address(self.mail)?,
            part: ground.address(self.part)?,
            table: ground.address(self.table)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            partial: ground.address(self.partial)?,
            blocks: ground.address(self.blocks)?,
            scores: ground.address(self.scores)?,
            x: ground.address(self.x)?,
            meet: ground.address(self.meet)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_exit_47)(&raw, queue) }, of.why)
    }
}

/// Send fp12 O or down and take the same mail and norms as sandwich
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Twelve {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub most: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// 1..=80
    pub rows: i32,
    /// 1024..=9984
    pub width: i32,
    /// 6656..=6656
    pub columns: i32,
    /// 4..=16
    pub parts: i32,
    pub factor: f32,
    /// 0..=1
    pub eight: i32,
    /// read: u8 [columns][(width * (96 - (31 * eight))) / 64], at a multiple of 16
    pub codes: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    pub post_eps: f32,
    pub next_eps: f32,
    pub next_gemma: bool,
    /// written: half [rows][columns], at a multiple of 16
    pub hidden: Spot,
    /// read and written: half [rows][columns], at a multiple of 16
    pub past: Spot,
    /// read: half [columns], at a multiple of 16
    pub post: Spot,
    /// read: half [columns], at a multiple of 16
    pub next: Spot,
}

#[repr(C)]
pub(crate) struct RawTwelve {
    rank: i32,
    cards: i32,
    most: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    width: i32,
    columns: i32,
    parts: i32,
    factor: f32,
    eight: i32,
    codes: u64,
    input: u64,
    post_eps: f32,
    next_eps: f32,
    next_gemma: i32,
    hidden: u64,
    past: u64,
    post: u64,
    next: u64,
}
const _: () = assert!(size_of::<RawTwelve>() == 144 && std::mem::offset_of!(RawTwelve, next) == 136);

impl Twelve {
    pub const NAME: &'static str = "links_twelve";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes(most: i32, cards: i32, columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(768), whole(most)), times(times(times(whole(4), whole(cards)), whole(most)), whole(columns)))])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32, eight: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(times(whole(width), less(whole(96), times(whole(31), whole(eight)))), whole(64))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("most", &[self.most], 1..=4096)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(self.most, self.cards, self.columns), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(self.most, self.cards, self.columns), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(self.most, self.cards, self.columns), 16))?;
        range("rows", &[self.rows], 1..=80)?;
        range("width", &[self.width], 1024..=9984)?;
        range("columns", &[self.columns], 6656..=6656)?;
        range("parts", &[self.parts], 4..=16)?;
        range("eight", &[self.eight], 0..=1)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width, self.eight), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows, self.columns), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows, self.columns), 16)?;
        self.post.takes("post", Self::post_bytes(self.columns), 16)?;
        self.next.takes("next", Self::next_bytes(self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes(self.most, self.cards, self.columns)))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes(self.most, self.cards, self.columns)))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes(self.most, self.cards, self.columns)))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes(self.most, self.cards, self.columns)))),
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width, self.eight)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows, self.columns)))),
            Some((Use::InOut, "past", self.past.first(Self::past_bytes(self.rows, self.columns)))),
            Some((Use::In, "post", self.post.first(Self::post_bytes(self.columns)))),
            Some((Use::In, "next", self.next.first(Self::next_bytes(self.columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTwelve> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTwelve {
            rank: self.rank,
            cards: self.cards,
            most: self.most,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            parts: self.parts,
            factor: self.factor,
            eight: self.eight,
            codes: ground.address(self.codes)?,
            input: ground.address(self.input)?,
            post_eps: self.post_eps,
            next_eps: self.next_eps,
            next_gemma: i32::from(self.next_gemma),
            hidden: ground.address(self.hidden)?,
            past: ground.address(self.past)?,
            post: ground.address(self.post)?,
            next: ground.address(self.next)?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.twelve)(&raw, queue) }, of.why)
    }
}

/// Muse attend with full attention in Ink slabs of eight places
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttendEight {
    /// 1..=64
    pub rows: i32,
    /// 1..=64
    pub chats: i32,
    /// 1..=256
    pub tables: i32,
    /// 8..=16
    pub heads: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=8388608
    pub pages: i32,
    /// 0..=134217728
    pub reach: i32,
    pub eps: f32,
    pub scale: f32,
    /// read: i32 [chats + 1], at a multiple of 4; may be missing
    pub starts: Option<Spot>,
    /// read: i32 [chats], at a multiple of 4
    pub length: Spot,
    /// read: i32 [chats], at a multiple of 4; may be missing
    pub whose: Option<Spot>,
    /// read: i32 [rows], at a multiple of 4; may be missing
    pub positions: Option<Spot>,
    /// read: i32 [rows], at a multiple of 4
    pub places: Spot,
    /// read: i32 [tables][pages], at a multiple of 4
    pub table: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub family: Spot,
    /// read: f32 [reach][128], at a multiple of 16; may be missing
    pub angles: Option<Spot>,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [rows][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [rows][heads][128], at a multiple of 16
    pub q: Spot,
    /// read and written: u8 [slots][144], at a multiple of 16
    pub keys: Spot,
    /// read and written: u8 [slots][144], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [rows][heads][40][67], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
    /// 0..=32768
    pub soon_width: i32,
    /// read: u4 [6656][soon_width], at a multiple of 16; may be missing
    pub soon_codes: Option<Spot>,
    /// read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing
    pub soon_scales: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawAttendEight {
    rows: i32,
    chats: i32,
    tables: i32,
    heads: i32,
    slots: i32,
    pages: i32,
    reach: i32,
    eps: f32,
    scale: f32,
    starts: u64,
    length: u64,
    whose: u64,
    positions: u64,
    places: u64,
    table: u64,
    family: u64,
    angles: u64,
    gate: u64,
    k: u64,
    v: u64,
    q: u64,
    keys: u64,
    values: u64,
    sums: u64,
    output: u64,
    soon_width: i32,
    soon_codes: u64,
    soon_scales: u64,
}
const _: () = assert!(size_of::<RawAttendEight>() == 192 && std::mem::offset_of!(RawAttendEight, soon_scales) == 184);

impl AttendEight {
    pub const NAME: &'static str = "links_attend_eight";

    /// So many bytes `starts` has; none if the numbers make no size.
    pub fn starts_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[plus(whole(chats), whole(1))])
    }

    /// So many bytes `length` has; none if the numbers make no size.
    pub fn length_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `whose` has; none if the numbers make no size.
    pub fn whose_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(tables: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(tables), whole(pages)])
    }

    /// So many bytes `family` has; none if the numbers make no size.
    pub fn family_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(reach: i32) -> Option<u64> {
        bytes(32, &[whole(reach), whole(128)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(144)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(144)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(heads), whole(40), whole(67)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `soon_codes` has; none if the numbers make no size.
    pub fn soon_codes_bytes(soon_width: i32) -> Option<u64> {
        bytes(4, &[whole(6656), whole(soon_width)])
    }

    /// So many bytes `soon_scales` has; none if the numbers make no size.
    pub fn soon_scales_bytes(soon_width: i32) -> Option<u64> {
        bytes(8, &[whole(6656), over(whole(soon_width), whole(16))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("chats", &[self.chats], 1..=64)?;
        range("tables", &[self.tables], 1..=256)?;
        range("heads", &[self.heads], 8..=16)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        range("reach", &[self.reach], 0..=134217728)?;
        self.starts.map_or(Ok(()), |spot| spot.takes("starts", Self::starts_bytes(self.chats), 4))?;
        self.length.takes("length", Self::length_bytes(self.chats), 4)?;
        self.whose.map_or(Ok(()), |spot| spot.takes("whose", Self::whose_bytes(self.chats), 4))?;
        self.positions.map_or(Ok(()), |spot| spot.takes("positions", Self::positions_bytes(self.rows), 4))?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.tables, self.pages), 4)?;
        self.family.takes("family", Self::family_bytes(self.rows), 4)?;
        self.angles.map_or(Ok(()), |spot| spot.takes("angles", Self::angles_bytes(self.reach), 16))?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows, self.heads), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        range("soon_width", &[self.soon_width], 0..=32768)?;
        self.soon_codes.map_or(Ok(()), |spot| spot.takes("soon_codes", Self::soon_codes_bytes(self.soon_width), 16))?;
        self.soon_scales.map_or(Ok(()), |spot| spot.takes("soon_scales", Self::soon_scales_bytes(self.soon_width), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.starts.map(|spot| (Use::In, "starts", spot.first(Self::starts_bytes(self.chats)))),
            Some((Use::In, "length", self.length.first(Self::length_bytes(self.chats)))),
            self.whose.map(|spot| (Use::In, "whose", spot.first(Self::whose_bytes(self.chats)))),
            self.positions.map(|spot| (Use::In, "positions", spot.first(Self::positions_bytes(self.rows)))),
            Some((Use::In, "places", self.places.first(Self::places_bytes(self.rows)))),
            Some((Use::In, "table", self.table.first(Self::table_bytes(self.tables, self.pages)))),
            Some((Use::In, "family", self.family.first(Self::family_bytes(self.rows)))),
            self.angles.map(|spot| (Use::In, "angles", spot.first(Self::angles_bytes(self.reach)))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads)))),
            Some((Use::In, "k", self.k.first(Self::k_bytes(self.rows)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.rows)))),
            Some((Use::InOut, "q", self.q.first(Self::q_bytes(self.rows, self.heads)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.slots)))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows, self.heads)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads)))),
            self.soon_codes.map(|spot| (Use::In, "soon_codes", spot.first(Self::soon_codes_bytes(self.soon_width)))),
            self.soon_scales.map(|spot| (Use::In, "soon_scales", spot.first(Self::soon_scales_bytes(self.soon_width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawAttendEight> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawAttendEight {
            rows: self.rows,
            chats: self.chats,
            tables: self.tables,
            heads: self.heads,
            slots: self.slots,
            pages: self.pages,
            reach: self.reach,
            eps: self.eps,
            scale: self.scale,
            starts: self.starts.map_or(Ok(0), |spot| ground.address(spot))?,
            length: ground.address(self.length)?,
            whose: self.whose.map_or(Ok(0), |spot| ground.address(spot))?,
            positions: self.positions.map_or(Ok(0), |spot| ground.address(spot))?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            family: ground.address(self.family)?,
            angles: self.angles.map_or(Ok(0), |spot| ground.address(spot))?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            q: ground.address(self.q)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
            soon_width: self.soon_width,
            soon_codes: self.soon_codes.map_or(Ok(0), |spot| ground.address(spot))?,
            soon_scales: self.soon_scales.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Links, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.attend_eight)(&raw, queue) }, of.why)
    }
}
