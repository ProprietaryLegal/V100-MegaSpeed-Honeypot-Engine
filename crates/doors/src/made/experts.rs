// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/experts/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Experts {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    route: unsafe extern "C" fn(*const RawRoute, Handle) -> i32,
    skinny: unsafe extern "C" fn(*const RawSkinny, Handle) -> i32,
    shared: unsafe extern "C" fn(*const RawShared, Handle) -> i32,
    direct: unsafe extern "C" fn(*const RawDirect, Handle) -> i32,
    squared: unsafe extern "C" fn(*const RawSquared, Handle) -> i32,
    nano_read_join: unsafe extern "C" fn(*const RawNanoReadJoin, Handle) -> i32,
    nano_read_tail: unsafe extern "C" fn(*const RawNanoReadTail, Handle) -> i32,
    nano_read_down: unsafe extern "C" fn(*const RawNanoReadDown, Handle) -> i32,
    nano_read_linear: unsafe extern "C" fn(*const RawNanoReadLinear, Handle) -> i32,
    nano_read_router: unsafe extern "C" fn(*const RawNanoReadRouter, Handle) -> i32,
    choose_ten: unsafe extern "C" fn(*const RawChooseTen, Handle) -> i32,
    latent: unsafe extern "C" fn(*const RawLatent, Handle) -> i32,
    nano_read_beside: unsafe extern "C" fn(*const RawNanoReadBeside, Handle) -> i32,
    nano_pass_mix: unsafe extern "C" fn(*const RawNanoPassMix, Handle) -> i32,
    nano_read: unsafe extern "C" fn(*const RawNanoRead, Handle) -> i32,
    rank_slots: unsafe extern "C" fn(*const RawRankSlots, Handle) -> i32,
    bank: unsafe extern "C" fn(*const RawBank, Handle) -> i32,
    six_moe: unsafe extern "C" fn(*const RawSixMoe, Handle) -> i32,
    six_balance: unsafe extern "C" fn(*const RawSixBalance, Handle) -> i32,
    eight_moe: unsafe extern "C" fn(*const RawEightMoe, Handle) -> i32,
    eight_balance: unsafe extern "C" fn(*const RawEightBalance, Handle) -> i32,
    flash_read: unsafe extern "C" fn(*const RawFlashRead, Handle) -> i32,
    flash_third: unsafe extern "C" fn(*const RawFlashThird, Handle) -> i32,
    flash_act: unsafe extern "C" fn(*const RawFlashAct, Handle) -> i32,
    flash_join: unsafe extern "C" fn(*const RawFlashJoin, Handle) -> i32,
    flash_join_post: unsafe extern "C" fn(*const RawFlashJoinPost, Handle) -> i32,
    qwen_route: unsafe extern "C" fn(*const RawQwenRoute, Handle) -> i32,
    qwen_send: unsafe extern "C" fn(*const RawQwenSend, Handle) -> i32,
    qwen_moe: unsafe extern "C" fn(*const RawQwenMoe, Handle) -> i32,
    qwen_moe_one: unsafe extern "C" fn(*const RawQwenMoeOne, Handle) -> i32,
    qwen_moe_twelve_one: unsafe extern "C" fn(*const RawQwenMoeTwelveOne, Handle) -> i32,
    qwen_wide_one: unsafe extern "C" fn(*const RawQwenWideOne, Handle) -> i32,
    qwen_wide_twelve_one: unsafe extern "C" fn(*const RawQwenWideTwelveOne, Handle) -> i32,
    qwen_post_one: unsafe extern "C" fn(*const RawQwenPostOne, Handle) -> i32,
    flash_logits: unsafe extern "C" fn(*const RawFlashLogits, Handle) -> i32,
    flash_choose: unsafe extern "C" fn(*const RawFlashChoose, Handle) -> i32,
    qwen_long_route: unsafe extern "C" fn(*const RawQwenLongRoute, Handle) -> i32,
    qwen_rows: unsafe extern "C" fn(*const RawQwenRows, Handle) -> i32,
    qwen_rows_one: unsafe extern "C" fn(*const RawQwenRowsOne, Handle) -> i32,
    qwen_shared_one: unsafe extern "C" fn(*const RawQwenSharedOne, Handle) -> i32,
    qwen_short_gate: unsafe extern "C" fn(*const RawQwenShortGate, Handle) -> i32,
    placed_six: unsafe extern "C" fn(*const RawPlacedSix, Handle) -> i32,
    placed_read: unsafe extern "C" fn(*const RawPlacedRead, Handle) -> i32,
    keep: unsafe extern "C" fn(*const RawKeep, Handle) -> i32,
    keep_six: unsafe extern "C" fn(*const RawKeepSix, Handle) -> i32,
    forget: unsafe extern "C" fn(*const RawForget, Handle) -> i32,
    time_read: unsafe extern "C" fn(*const RawTimeRead, Handle) -> i32,
    split_read: unsafe extern "C" fn(*const RawSplitRead, Handle) -> i32,
    prefetch_read: unsafe extern "C" fn(*const RawPrefetchRead, Handle) -> i32,
    split_sweep: unsafe extern "C" fn(*const RawSplitSweep, Handle) -> i32,
    sweep_send: unsafe extern "C" fn(*const RawSweepSend, Handle) -> i32,
    sweep_sum: unsafe extern "C" fn(*const RawSweepSum, Handle) -> i32,
    bank_choose: unsafe extern "C" fn(*const RawBankChoose, Handle) -> i32,
    refill: unsafe extern "C" fn(*const RawRefill, Handle) -> i32,
    bank_bring: unsafe extern "C" fn(*const RawBankBring, Handle) -> i32,
    bank_rest: unsafe extern "C" fn(*const RawBankRest, Handle) -> i32,
    bank_gate: unsafe extern "C" fn(*const RawBankGate, Handle) -> i32,
    bank_down: unsafe extern "C" fn(*const RawBankDown, Handle) -> i32,
    bank_keep: unsafe extern "C" fn(*const RawBankKeep, Handle) -> i32,
    sweep_post: unsafe extern "C" fn(*const RawSweepPost, Handle) -> i32,
    host_six: unsafe extern "C" fn(*const RawHostSix, Handle) -> i32,
    host_post: unsafe extern "C" fn(*const RawHostPost, Handle) -> i32,
    host_sum: unsafe extern "C" fn(*const RawHostSum, Handle) -> i32,
    exl3_read: unsafe extern "C" fn(*const RawExl3Read, Handle) -> i32,
    mixed_read: unsafe extern "C" fn(*const RawMixedRead, Handle) -> i32,
    crew_six: unsafe extern "C" fn(*const RawCrewSix, Handle) -> i32,
    crew_eight: unsafe extern "C" fn(*const RawCrewEight, Handle) -> i32,
}

impl Experts {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "experts")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("experts", library.entry::<unsafe extern "C" fn() -> u64>("experts_doors")?(), 0xeb9296e0ea57f7be)?;
            Ok(Self {
                why: library.entry("experts_why")?,
                ready: library.entry("experts_open")?,
                route: library.entry("experts_route")?,
                skinny: library.entry("experts_skinny")?,
                shared: library.entry("experts_shared")?,
                direct: library.entry("experts_direct")?,
                squared: library.entry("experts_squared")?,
                nano_read_join: library.entry("experts_nano_read_join")?,
                nano_read_tail: library.entry("experts_nano_read_tail")?,
                nano_read_down: library.entry("experts_nano_read_down")?,
                nano_read_linear: library.entry("experts_nano_read_linear")?,
                nano_read_router: library.entry("experts_nano_read_router")?,
                choose_ten: library.entry("experts_choose_ten")?,
                latent: library.entry("experts_latent")?,
                nano_read_beside: library.entry("experts_nano_read_beside")?,
                nano_pass_mix: library.entry("experts_nano_pass_mix")?,
                nano_read: library.entry("experts_nano_read")?,
                rank_slots: library.entry("experts_rank_slots")?,
                bank: library.entry("experts_bank")?,
                six_moe: library.entry("experts_six_moe")?,
                six_balance: library.entry("experts_six_balance")?,
                eight_moe: library.entry("experts_eight_moe")?,
                eight_balance: library.entry("experts_eight_balance")?,
                flash_read: library.entry("experts_flash_read")?,
                flash_third: library.entry("experts_flash_third")?,
                flash_act: library.entry("experts_flash_act")?,
                flash_join: library.entry("experts_flash_join")?,
                flash_join_post: library.entry("experts_flash_join_post")?,
                qwen_route: library.entry("experts_qwen_route")?,
                qwen_send: library.entry("experts_qwen_send")?,
                qwen_moe: library.entry("experts_qwen_moe")?,
                qwen_moe_one: library.entry("experts_qwen_moe_one")?,
                qwen_moe_twelve_one: library.entry("experts_qwen_moe_twelve_one")?,
                qwen_wide_one: library.entry("experts_qwen_wide_one")?,
                qwen_wide_twelve_one: library.entry("experts_qwen_wide_twelve_one")?,
                qwen_post_one: library.entry("experts_qwen_post_one")?,
                flash_logits: library.entry("experts_flash_logits")?,
                flash_choose: library.entry("experts_flash_choose")?,
                qwen_long_route: library.entry("experts_qwen_long_route")?,
                qwen_rows: library.entry("experts_qwen_rows")?,
                qwen_rows_one: library.entry("experts_qwen_rows_one")?,
                qwen_shared_one: library.entry("experts_qwen_shared_one")?,
                qwen_short_gate: library.entry("experts_qwen_short_gate")?,
                placed_six: library.entry("experts_placed_six")?,
                placed_read: library.entry("experts_placed_read")?,
                keep: library.entry("experts_keep")?,
                keep_six: library.entry("experts_keep_six")?,
                forget: library.entry("experts_forget")?,
                time_read: library.entry("experts_time_read")?,
                split_read: library.entry("experts_split_read")?,
                prefetch_read: library.entry("experts_prefetch_read")?,
                split_sweep: library.entry("experts_split_sweep")?,
                sweep_send: library.entry("experts_sweep_send")?,
                sweep_sum: library.entry("experts_sweep_sum")?,
                bank_choose: library.entry("experts_bank_choose")?,
                refill: library.entry("experts_refill")?,
                bank_bring: library.entry("experts_bank_bring")?,
                bank_rest: library.entry("experts_bank_rest")?,
                bank_gate: library.entry("experts_bank_gate")?,
                bank_down: library.entry("experts_bank_down")?,
                bank_keep: library.entry("experts_bank_keep")?,
                sweep_post: library.entry("experts_sweep_post")?,
                host_six: library.entry("experts_host_six")?,
                host_post: library.entry("experts_host_post")?,
                host_sum: library.entry("experts_host_sum")?,
                exl3_read: library.entry("experts_exl3_read")?,
                mixed_read: library.entry("experts_mixed_read")?,
                crew_six: library.entry("experts_crew_six")?,
                crew_eight: library.entry("experts_crew_eight")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("experts_open", (self.ready)(queue), self.why) }
    }
}

/// Softmax over 256, select eight, renormalize, group slots by expert
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub router: Spot,
    /// written: f32 [rows][8], at a multiple of 4. descending score, lower expert on a tie
    pub weights: Spot,
    /// written: i32 [rows * 8], at a multiple of 4. slots 8*r+j sorted by (expert,slot)
    pub perm: Spot,
    /// written: i32 [rows * 8], at a multiple of 4. distinct experts ascending, then -1
    pub ids: Spot,
    /// written: i32 [(rows * 8) + 1], at a multiple of 4. prefix counts starting at 0, pad with 8*rows
    pub offsets: Spot,
}

#[repr(C)]
pub(crate) struct RawRoute {
    rows: i32,
    hidden: u64,
    router: u64,
    weights: u64,
    perm: u64,
    ids: u64,
    offsets: u64,
}
const _: () = assert!(size_of::<RawRoute>() == 56 && std::mem::offset_of!(RawRoute, offsets) == 48);

impl Route {
    pub const NAME: &'static str = "experts_route";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(8)), whole(1))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "perm", self.perm.first(Self::perm_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "offsets", self.offsets.first(Self::offsets_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRoute> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRoute {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            weights: ground.address(self.weights)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            offsets: ground.address(self.offsets)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.route)(&raw, queue) }, of.why)
    }
}

/// NVFP4 W13 SwiGLU and W2, weighted sum of eight routed experts
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Skinny {
    /// 1..=4096
    pub rows: i32,
    /// 128..=512. only 128 (TP4) or 512 (TP1)
    pub width: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: f32 [rows][8], at a multiple of 4
    pub weights: Spot,
    /// read: i32 [rows * 8], at a multiple of 4
    pub perm: Spot,
    /// read: i32 [rows * 8], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [(rows * 8) + 1], at a multiple of 4
    pub offsets: Spot,
    /// read: u4 [256][2][width][2048], at a multiple of 16. gate then up inside each expert
    pub w13: Spot,
    /// read: u8 [256][2][width][128], at a multiple of 16
    pub s13: Spot,
    /// read: f32 [256], at a multiple of 4. one common gate/up global per expert
    pub g13: Spot,
    /// read: u4 [256][2048][width], at a multiple of 16
    pub w2: Spot,
    /// read: u8 [256][2048][width / 16], at a multiple of 16
    pub s2: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g2: Spot,
    /// work space: half [rows][8][width], at a multiple of 16. SiLU(gate*x) * (up*x), no clamp
    pub middle: Spot,
    /// work space: f32 [rows][8][2048], at a multiple of 4
    pub partial: Spot,
    /// written: f32 [rows][2048], at a multiple of 4. sum weighted W2*middle, rank-local
    pub routed: Spot,
}

#[repr(C)]
pub(crate) struct RawSkinny {
    rows: i32,
    width: i32,
    hidden: u64,
    weights: u64,
    perm: u64,
    ids: u64,
    offsets: u64,
    w13: u64,
    s13: u64,
    g13: u64,
    w2: u64,
    s2: u64,
    g2: u64,
    middle: u64,
    partial: u64,
    routed: u64,
}
const _: () = assert!(size_of::<RawSkinny>() == 120 && std::mem::offset_of!(RawSkinny, routed) == 112);

impl Skinny {
    pub const NAME: &'static str = "experts_skinny";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(8)), whole(1))])
    }

    /// So many bytes `w13` has; none if the numbers make no size.
    pub fn w13_bytes(width: i32) -> Option<u64> {
        bytes(4, &[whole(256), whole(2), whole(width), whole(2048)])
    }

    /// So many bytes `s13` has; none if the numbers make no size.
    pub fn s13_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(256), whole(2), whole(width), whole(128)])
    }

    /// So many bytes `g13` has; none if the numbers make no size.
    pub fn g13_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes(width: i32) -> Option<u64> {
        bytes(4, &[whole(256), whole(2048), whole(width)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(256), whole(2048), over(whole(width), whole(16))])
    }

    /// So many bytes `g2` has; none if the numbers make no size.
    pub fn g2_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(width)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8), whole(2048)])
    }

    /// So many bytes `routed` has; none if the numbers make no size.
    pub fn routed_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 128..=512)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows), 4)?;
        self.w13.takes("w13", Self::w13_bytes(self.width), 16)?;
        self.s13.takes("s13", Self::s13_bytes(self.width), 16)?;
        self.g13.takes("g13", Self::g13_bytes(), 4)?;
        self.w2.takes("w2", Self::w2_bytes(self.width), 16)?;
        self.s2.takes("s2", Self::s2_bytes(self.width), 16)?;
        self.g2.takes("g2", Self::g2_bytes(), 4)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows, self.width), 16)?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 4)?;
        self.routed.takes("routed", Self::routed_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::In, "perm", self.perm.first(Self::perm_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "offsets", self.offsets.first(Self::offsets_bytes(self.rows))),
            (Use::In, "w13", self.w13.first(Self::w13_bytes(self.width))),
            (Use::In, "s13", self.s13.first(Self::s13_bytes(self.width))),
            (Use::In, "g13", self.g13.first(Self::g13_bytes())),
            (Use::In, "w2", self.w2.first(Self::w2_bytes(self.width))),
            (Use::In, "s2", self.s2.first(Self::s2_bytes(self.width))),
            (Use::In, "g2", self.g2.first(Self::g2_bytes())),
            (Use::Work, "middle", self.middle.first(Self::middle_bytes(self.rows, self.width))),
            (Use::Work, "partial", self.partial.first(Self::partial_bytes(self.rows))),
            (Use::Out, "routed", self.routed.first(Self::routed_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSkinny> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSkinny {
            rows: self.rows,
            width: self.width,
            hidden: ground.address(self.hidden)?,
            weights: ground.address(self.weights)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            offsets: ground.address(self.offsets)?,
            w13: ground.address(self.w13)?,
            s13: ground.address(self.s13)?,
            g13: ground.address(self.g13)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            g2: ground.address(self.g2)?,
            middle: ground.address(self.middle)?,
            partial: ground.address(self.partial)?,
            routed: ground.address(self.routed)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.skinny)(&raw, queue) }, of.why)
    }
}

/// Add the sigmoid-gated shared SwiGLU to the rank-summed routed output
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shared {
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: f32 [rows][2048], at a multiple of 4
    pub routed: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub gate: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub up: Spot,
    /// read: half [2048][512], at a multiple of 16
    pub down: Spot,
    /// read: half [2048], at a multiple of 16. multiply shared output by sigmoid(dot(bypass,hidden))
    pub bypass: Spot,
    /// work space: half [rows][512], at a multiple of 16
    pub middle: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub result: Spot,
}

#[repr(C)]
pub(crate) struct RawShared {
    rows: i32,
    hidden: u64,
    routed: u64,
    gate: u64,
    up: u64,
    down: u64,
    bypass: u64,
    middle: u64,
    result: u64,
}
const _: () = assert!(size_of::<RawShared>() == 72 && std::mem::offset_of!(RawShared, result) == 64);

impl Shared {
    pub const NAME: &'static str = "experts_shared";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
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

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(512)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `result` has; none if the numbers make no size.
    pub fn result_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.routed.takes("routed", Self::routed_bytes(self.rows), 4)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows), 16)?;
        self.result.takes("result", Self::result_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "routed", self.routed.first(Self::routed_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes())),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "bypass", self.bypass.first(Self::bypass_bytes())),
            (Use::Work, "middle", self.middle.first(Self::middle_bytes(self.rows))),
            (Use::Out, "result", self.result.first(Self::result_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawShared> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawShared {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            routed: ground.address(self.routed)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            down: ground.address(self.down)?,
            bypass: ground.address(self.bypass)?,
            middle: ground.address(self.middle)?,
            result: ground.address(self.result)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.shared)(&raw, queue) }, of.why)
    }
}

/// One group per chosen slot, in row order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Direct {
    /// 1..=8
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub router: Spot,
    /// written: f32 [rows][8], at a multiple of 4
    pub weights: Spot,
    /// written: i32 [rows * 8], at a multiple of 4
    pub perm: Spot,
    /// written: i32 [rows * 8], at a multiple of 4
    pub ids: Spot,
    /// written: i32 [(rows * 8) + 1], at a multiple of 4
    pub offsets: Spot,
}

#[repr(C)]
pub(crate) struct RawDirect {
    rows: i32,
    hidden: u64,
    router: u64,
    weights: u64,
    perm: u64,
    ids: u64,
    offsets: u64,
}
const _: () = assert!(size_of::<RawDirect>() == 56 && std::mem::offset_of!(RawDirect, offsets) == 48);

impl Direct {
    pub const NAME: &'static str = "experts_direct";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(8)), whole(1))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "perm", self.perm.first(Self::perm_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "offsets", self.offsets.first(Self::offsets_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDirect> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDirect {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            weights: ground.address(self.weights)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            offsets: ground.address(self.offsets)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.direct)(&raw, queue) }, of.why)
    }
}

/// Tanh-clamped squared ReLU after dense or shared first projection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Squared {
    /// 1..=4096
    pub rows: i32,
    /// 1024..=6144
    pub width: i32,
    /// read and written: half [rows][width], at a multiple of 16. max(0,16*tanh(x/16))^2
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawSquared {
    rows: i32,
    width: i32,
    hidden: u64,
}
const _: () = assert!(size_of::<RawSquared>() == 16 && std::mem::offset_of!(RawSquared, hidden) == 8);

impl Squared {
    pub const NAME: &'static str = "experts_squared";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 1024..=6144)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows, self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows, self.width))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSquared> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSquared {
            rows: self.rows,
            width: self.width,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.squared)(&raw, queue) }, of.why)
    }
}

/// Gather quarter-row routing and latent input for the TP4 prompt
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadJoin {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box3: Spot,
    /// 512..=4096. multiple of 512
    pub rows: i32,
    /// read: i32 [rows / 4][10], at a multiple of 4
    pub local_ids: Spot,
    /// read: f32 [rows / 4][10], at a multiple of 4
    pub local_gains: Spot,
    /// read: half [rows / 4][768], at a multiple of 16
    pub local_latent: Spot,
    /// written: i32 [rows][10], at a multiple of 4
    pub ids: Spot,
    /// written: f32 [rows][10], at a multiple of 4
    pub gains: Spot,
    /// written: half [rows][768], at a multiple of 16
    pub latent: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadJoin {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    local_ids: u64,
    local_gains: u64,
    local_latent: u64,
    ids: u64,
    gains: u64,
    latent: u64,
}
const _: () = assert!(size_of::<RawNanoReadJoin>() == 104 && std::mem::offset_of!(RawNanoReadJoin, latent) == 96);

impl NanoReadJoin {
    pub const NAME: &'static str = "experts_nano_read_join";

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

    /// So many bytes `local_ids` has; none if the numbers make no size.
    pub fn local_ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[over(whole(rows), whole(4)), whole(10)])
    }

    /// So many bytes `local_gains` has; none if the numbers make no size.
    pub fn local_gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[over(whole(rows), whole(4)), whole(10)])
    }

    /// So many bytes `local_latent` has; none if the numbers make no size.
    pub fn local_latent_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(whole(rows), whole(4)), whole(768)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `latent` has; none if the numbers make no size.
    pub fn latent_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.cards, self.stride), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.cards, self.stride), 16)?;
        range("rows", &[self.rows], 512..=4096)?;
        self.local_ids.takes("local_ids", Self::local_ids_bytes(self.rows), 4)?;
        self.local_gains.takes("local_gains", Self::local_gains_bytes(self.rows), 4)?;
        self.local_latent.takes("local_latent", Self::local_latent_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.latent.takes("latent", Self::latent_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.cards, self.stride))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.cards, self.stride))),
            (Use::In, "local_ids", self.local_ids.first(Self::local_ids_bytes(self.rows))),
            (Use::In, "local_gains", self.local_gains.first(Self::local_gains_bytes(self.rows))),
            (Use::In, "local_latent", self.local_latent.first(Self::local_latent_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::Out, "latent", self.latent.first(Self::latent_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadJoin> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadJoin {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            local_ids: ground.address(self.local_ids)?,
            local_gains: ground.address(self.local_gains)?,
            local_latent: ground.address(self.local_latent)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
            latent: ground.address(self.latent)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_join)(&raw, queue) }, of.why)
    }
}

/// Gather uneven quarters of the Nano routing and latent input
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadTail {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box3: Spot,
    /// 512..=4096
    pub rows: i32,
    /// read: i32 [up((rows - rank), 4) / 4][10], at a multiple of 4
    pub local_ids: Spot,
    /// read: f32 [up((rows - rank), 4) / 4][10], at a multiple of 4
    pub local_gains: Spot,
    /// read: half [up((rows - rank), 4) / 4][768], at a multiple of 16
    pub local_latent: Spot,
    /// written: i32 [rows][10], at a multiple of 4
    pub ids: Spot,
    /// written: f32 [rows][10], at a multiple of 4
    pub gains: Spot,
    /// written: half [rows][768], at a multiple of 16
    pub latent: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadTail {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    local_ids: u64,
    local_gains: u64,
    local_latent: u64,
    ids: u64,
    gains: u64,
    latent: u64,
}
const _: () = assert!(size_of::<RawNanoReadTail>() == 104 && std::mem::offset_of!(RawNanoReadTail, latent) == 96);

impl NanoReadTail {
    pub const NAME: &'static str = "experts_nano_read_tail";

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

    /// So many bytes `local_ids` has; none if the numbers make no size.
    pub fn local_ids_bytes(rows: i32, rank: i32) -> Option<u64> {
        bytes(32, &[over(up(less(whole(rows), whole(rank)), whole(4)), whole(4)), whole(10)])
    }

    /// So many bytes `local_gains` has; none if the numbers make no size.
    pub fn local_gains_bytes(rows: i32, rank: i32) -> Option<u64> {
        bytes(32, &[over(up(less(whole(rows), whole(rank)), whole(4)), whole(4)), whole(10)])
    }

    /// So many bytes `local_latent` has; none if the numbers make no size.
    pub fn local_latent_bytes(rows: i32, rank: i32) -> Option<u64> {
        bytes(16, &[over(up(less(whole(rows), whole(rank)), whole(4)), whole(4)), whole(768)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `latent` has; none if the numbers make no size.
    pub fn latent_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.cards, self.stride), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.cards, self.stride), 16)?;
        range("rows", &[self.rows], 512..=4096)?;
        self.local_ids.takes("local_ids", Self::local_ids_bytes(self.rows, self.rank), 4)?;
        self.local_gains.takes("local_gains", Self::local_gains_bytes(self.rows, self.rank), 4)?;
        self.local_latent.takes("local_latent", Self::local_latent_bytes(self.rows, self.rank), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.latent.takes("latent", Self::latent_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.cards, self.stride))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.cards, self.stride))),
            (Use::In, "local_ids", self.local_ids.first(Self::local_ids_bytes(self.rows, self.rank))),
            (Use::In, "local_gains", self.local_gains.first(Self::local_gains_bytes(self.rows, self.rank))),
            (Use::In, "local_latent", self.local_latent.first(Self::local_latent_bytes(self.rows, self.rank))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::Out, "latent", self.latent.first(Self::latent_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadTail> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadTail {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            local_ids: ground.address(self.local_ids)?,
            local_gains: ground.address(self.local_gains)?,
            local_latent: ground.address(self.local_latent)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
            latent: ground.address(self.latent)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_tail)(&raw, queue) }, of.why)
    }
}

/// Nano routed projection with 16 ordered FP32 part sums
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadDown {
    /// 256..=1024. 256 or 1024
    pub rows: i32,
    /// read: half [rows][3072], at a multiple of 16
    pub input: Spot,
    /// read: half [768][3072], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][768], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadDown {
    rows: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadDown>() == 32 && std::mem::offset_of!(RawNanoReadDown, output) == 24);

impl NanoReadDown {
    pub const NAME: &'static str = "experts_nano_read_down";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(768), whole(3072)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 256..=1024)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadDown> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadDown {
            rows: self.rows,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_down)(&raw, queue) }, of.why)
    }
}

/// Nano 3072-wide prompt inputs with one FP32 sum
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadLinear {
    /// 65..=4096
    pub rows: i32,
    /// 512..=12288
    pub columns: i32,
    /// read: half [rows][3072], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][3072], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadLinear {
    rows: i32,
    columns: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadLinear>() == 32 && std::mem::offset_of!(RawNanoReadLinear, output) == 24);

impl NanoReadLinear {
    pub const NAME: &'static str = "experts_nano_read_linear";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(3072)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 65..=4096)?;
        range("columns", &[self.columns], 512..=12288)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadLinear> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadLinear {
            rows: self.rows,
            columns: self.columns,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_linear)(&raw, queue) }, of.why)
    }
}

/// Nano prompt 512-way router with FP32 scores and ten stable winners
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadRouter {
    /// 65..=4096
    pub rows: i32,
    /// read: half [rows][3072], at a multiple of 16
    pub shortcut: Spot,
    /// read: half [512][3072], at a multiple of 16
    pub gate: Spot,
    /// read: f32 [512], at a multiple of 4
    pub bias: Spot,
    /// work space: f32 [rows][512], at a multiple of 4
    pub logits: Spot,
    /// written: i32 [rows][10], at a multiple of 4
    pub ids: Spot,
    /// written: f32 [rows][10], at a multiple of 4
    pub gains: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadRouter {
    rows: i32,
    shortcut: u64,
    gate: u64,
    bias: u64,
    logits: u64,
    ids: u64,
    gains: u64,
}
const _: () = assert!(size_of::<RawNanoReadRouter>() == 56 && std::mem::offset_of!(RawNanoReadRouter, gains) == 48);

impl NanoReadRouter {
    pub const NAME: &'static str = "experts_nano_read_router";

    /// So many bytes `shortcut` has; none if the numbers make no size.
    pub fn shortcut_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(3072)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 65..=4096)?;
        self.shortcut.takes("shortcut", Self::shortcut_bytes(self.rows), 16)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 4)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "shortcut", self.shortcut.first(Self::shortcut_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::Work, "logits", self.logits.first(Self::logits_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "gains", self.gains.first(Self::gains_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadRouter> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadRouter {
            rows: self.rows,
            shortcut: ground.address(self.shortcut)?,
            gate: ground.address(self.gate)?,
            bias: ground.address(self.bias)?,
            logits: ground.address(self.logits)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_router)(&raw, queue) }, of.why)
    }
}

/// Score the pre-mixer shortcut and return ten normalized sigmoid weights
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChooseTen {
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][3072], at a multiple of 16
    pub shortcut: Spot,
    /// read: half [512][3072], at a multiple of 16
    pub gate: Spot,
    /// read: f32 [512], at a multiple of 4
    pub bias: Spot,
    /// written: i32 [rows][10], at a multiple of 4
    pub ids: Spot,
    /// written: f32 [rows][10], at a multiple of 4
    pub gains: Spot,
}

#[repr(C)]
pub(crate) struct RawChooseTen {
    rows: i32,
    shortcut: u64,
    gate: u64,
    bias: u64,
    ids: u64,
    gains: u64,
}
const _: () = assert!(size_of::<RawChooseTen>() == 48 && std::mem::offset_of!(RawChooseTen, gains) == 40);

impl ChooseTen {
    pub const NAME: &'static str = "experts_choose_ten";

    /// So many bytes `shortcut` has; none if the numbers make no size.
    pub fn shortcut_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(3072)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        self.shortcut.takes("shortcut", Self::shortcut_bytes(self.rows), 16)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "shortcut", self.shortcut.first(Self::shortcut_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "gains", self.gains.first(Self::gains_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawChooseTen> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawChooseTen {
            rows: self.rows,
            shortcut: ground.address(self.shortcut)?,
            gate: ground.address(self.gate)?,
            bias: ground.address(self.bias)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.choose_ten)(&raw, queue) }, of.why)
    }
}

/// MXFP4 feed-forward at width 768 with sharded expert interiors
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Latent {
    /// 1..=4096
    pub rows: i32,
    /// 1024..=2048
    pub width: i32,
    /// read: half [rows][768], at a multiple of 16
    pub x: Spot,
    /// read: i32 [rows][10], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [rows][10], at a multiple of 4
    pub gains: Spot,
    /// read: u8 [512][width][384], at a multiple of 16
    pub w1: Spot,
    /// read: u8 [512][width][24], at a multiple of 16
    pub s1: Spot,
    /// read: u8 [512][768][width / 2], at a multiple of 16
    pub w2: Spot,
    /// read: u8 [512][768][width / 32], at a multiple of 16
    pub s2: Spot,
    /// work space: half [rows][10][width], at a multiple of 16
    pub mid: Spot,
    /// written: half [rows][768], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatent {
    rows: i32,
    width: i32,
    x: u64,
    ids: u64,
    gains: u64,
    w1: u64,
    s1: u64,
    w2: u64,
    s2: u64,
    mid: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatent>() == 80 && std::mem::offset_of!(RawLatent, output) == 72);

impl Latent {
    pub const NAME: &'static str = "experts_latent";

    /// So many bytes `x` has; none if the numbers make no size.
    pub fn x_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `w1` has; none if the numbers make no size.
    pub fn w1_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(512), whole(width), whole(384)])
    }

    /// So many bytes `s1` has; none if the numbers make no size.
    pub fn s1_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(512), whole(width), whole(24)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(512), whole(768), over(whole(width), whole(2))])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(512), whole(768), over(whole(width), whole(32))])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(10), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 1024..=2048)?;
        self.x.takes("x", Self::x_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.w1.takes("w1", Self::w1_bytes(self.width), 16)?;
        self.s1.takes("s1", Self::s1_bytes(self.width), 16)?;
        self.w2.takes("w2", Self::w2_bytes(self.width), 16)?;
        self.s2.takes("s2", Self::s2_bytes(self.width), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows, self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "x", self.x.first(Self::x_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::In, "w1", self.w1.first(Self::w1_bytes(self.width))),
            (Use::In, "s1", self.s1.first(Self::s1_bytes(self.width))),
            (Use::In, "w2", self.w2.first(Self::w2_bytes(self.width))),
            (Use::In, "s2", self.s2.first(Self::s2_bytes(self.width))),
            (Use::Work, "mid", self.mid.first(Self::mid_bytes(self.rows, self.width))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatent> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatent {
            rows: self.rows,
            width: self.width,
            x: ground.address(self.x)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
            w1: ground.address(self.w1)?,
            s1: ground.address(self.s1)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent)(&raw, queue) }, of.why)
    }
}

/// One GDP span and its independent prompt experts
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadBeside {
    /// 1024..=4096
    pub rows: i32,
    /// 1..=24
    pub slots: i32,
    /// read: i32 [1][4], at a multiple of 4. 0, rows, slot or -1 for warmup, bank to begin in * 16 + save prompt
    pub banked: Spot,
    /// read: half [rows][4632], at a multiple of 16
    pub projected: Spot,
    /// read: half [4224][4], at a multiple of 16
    pub taps: Spot,
    /// read: half [6], at a multiple of 16
    pub decay: Spot,
    /// read: half [6], at a multiple of 16
    pub bias: Spot,
    /// read: half [6][64], at a multiple of 16
    pub norm: Spot,
    /// read and written: half [slots][10][3][4224], at a multiple of 16
    pub tail: Spot,
    /// read and written: f32 [slots][10][6][128][64], at a multiple of 4
    pub state: Spot,
    /// written: half [rows][6][64], at a multiple of 16
    pub mixed: Spot,
    /// work space: half [rows][4224], at a multiple of 16
    pub conv: Spot,
    /// work space: f32 [rows][6][64], at a multiple of 4
    pub gated: Spot,
    /// work space: half [up(rows, 16) / 16][6][18178], at a multiple of 16
    pub wy: Spot,
    /// read: half [rows][768], at a multiple of 16
    pub x: Spot,
    /// read: i32 [rows][10], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [rows][10], at a multiple of 4
    pub gains: Spot,
    /// read: u8 [512][1024][384], at a multiple of 16
    pub w1: Spot,
    /// read: u8 [512][1024][24], at a multiple of 16
    pub s1: Spot,
    /// read: u8 [512][768][512], at a multiple of 16
    pub w2: Spot,
    /// read: u8 [512][768][32], at a multiple of 16
    pub s2: Spot,
    /// work space: half [rows][10][1024], at a multiple of 16
    pub mid: Spot,
    /// written: half [rows][768], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadBeside {
    rows: i32,
    slots: i32,
    banked: u64,
    projected: u64,
    taps: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    tail: u64,
    state: u64,
    mixed: u64,
    conv: u64,
    gated: u64,
    wy: u64,
    x: u64,
    ids: u64,
    gains: u64,
    w1: u64,
    s1: u64,
    w2: u64,
    s2: u64,
    mid: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadBeside>() == 176 && std::mem::offset_of!(RawNanoReadBeside, output) == 168);

impl NanoReadBeside {
    pub const NAME: &'static str = "experts_nano_read_beside";

    /// So many bytes `banked` has; none if the numbers make no size.
    pub fn banked_bytes() -> Option<u64> {
        bytes(32, &[whole(1), whole(4)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4632)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes() -> Option<u64> {
        bytes(16, &[whole(4224), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes() -> Option<u64> {
        bytes(16, &[whole(6)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(6)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(64)])
    }

    /// So many bytes `tail` has; none if the numbers make no size.
    pub fn tail_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(10), whole(3), whole(4224)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(10), whole(6), whole(128), whole(64)])
    }

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6), whole(64)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4224)])
    }

    /// So many bytes `gated` has; none if the numbers make no size.
    pub fn gated_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6), whole(64)])
    }

    /// So many bytes `wy` has; none if the numbers make no size.
    pub fn wy_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(16)), whole(16)), whole(6), whole(18178)])
    }

    /// So many bytes `x` has; none if the numbers make no size.
    pub fn x_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `w1` has; none if the numbers make no size.
    pub fn w1_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(1024), whole(384)])
    }

    /// So many bytes `s1` has; none if the numbers make no size.
    pub fn s1_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(1024), whole(24)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(768), whole(512)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(768), whole(32)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(10), whole(1024)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1024..=4096)?;
        range("slots", &[self.slots], 1..=24)?;
        self.banked.takes("banked", Self::banked_bytes(), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows), 16)?;
        self.taps.takes("taps", Self::taps_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.tail.takes("tail", Self::tail_bytes(self.slots), 16)?;
        self.state.takes("state", Self::state_bytes(self.slots), 4)?;
        self.mixed.takes("mixed", Self::mixed_bytes(self.rows), 16)?;
        self.conv.takes("conv", Self::conv_bytes(self.rows), 16)?;
        self.gated.takes("gated", Self::gated_bytes(self.rows), 4)?;
        self.wy.takes("wy", Self::wy_bytes(self.rows), 16)?;
        self.x.takes("x", Self::x_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.w1.takes("w1", Self::w1_bytes(), 16)?;
        self.s1.takes("s1", Self::s1_bytes(), 16)?;
        self.w2.takes("w2", Self::w2_bytes(), 16)?;
        self.s2.takes("s2", Self::s2_bytes(), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "banked", self.banked.first(Self::banked_bytes())),
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows))),
            (Use::In, "taps", self.taps.first(Self::taps_bytes())),
            (Use::In, "decay", self.decay.first(Self::decay_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::InOut, "tail", self.tail.first(Self::tail_bytes(self.slots))),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.slots))),
            (Use::Out, "mixed", self.mixed.first(Self::mixed_bytes(self.rows))),
            (Use::Work, "conv", self.conv.first(Self::conv_bytes(self.rows))),
            (Use::Work, "gated", self.gated.first(Self::gated_bytes(self.rows))),
            (Use::Work, "wy", self.wy.first(Self::wy_bytes(self.rows))),
            (Use::In, "x", self.x.first(Self::x_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::In, "w1", self.w1.first(Self::w1_bytes())),
            (Use::In, "s1", self.s1.first(Self::s1_bytes())),
            (Use::In, "w2", self.w2.first(Self::w2_bytes())),
            (Use::In, "s2", self.s2.first(Self::s2_bytes())),
            (Use::Work, "mid", self.mid.first(Self::mid_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadBeside> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadBeside {
            rows: self.rows,
            slots: self.slots,
            banked: ground.address(self.banked)?,
            projected: ground.address(self.projected)?,
            taps: ground.address(self.taps)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            tail: ground.address(self.tail)?,
            state: ground.address(self.state)?,
            mixed: ground.address(self.mixed)?,
            conv: ground.address(self.conv)?,
            gated: ground.address(self.gated)?,
            wy: ground.address(self.wy)?,
            x: ground.address(self.x)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
            w1: ground.address(self.w1)?,
            s1: ground.address(self.s1)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_beside)(&raw, queue) }, of.why)
    }
}

/// A recurrence and the routed experts of a long pass, or one of them; what they make goes to the cards that keep the rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoPassMix {
    /// 0..=3
    pub rank: i32,
    /// 1..=4. one: a test on one card, only its own rows come out
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box0: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box1: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 65..=4096. of one chat, side by side, cut in four; the first cards have one more
    pub rows: i32,
    /// 1..=24
    pub slots: i32,
    /// read: i32 [1][4], at a multiple of 4; may be missing. 0, rows, slot or -1 for warmup, bank to begin in * 16 + save prompt
    pub banked: Option<Spot>,
    /// read: half [rows][4632], at a multiple of 16; may be missing
    pub projected: Option<Spot>,
    /// read: half [4224][4], at a multiple of 16; may be missing
    pub taps: Option<Spot>,
    /// read: half [6], at a multiple of 16; may be missing
    pub decay: Option<Spot>,
    /// read: half [6], at a multiple of 16; may be missing
    pub bias: Option<Spot>,
    /// read: half [6][64], at a multiple of 16; may be missing
    pub norm: Option<Spot>,
    /// read and written: half [slots][10][3][4224], at a multiple of 16; may be missing
    pub tail: Option<Spot>,
    /// read and written: f32 [slots][10][6][128][64], at a multiple of 4; may be missing
    pub state: Option<Spot>,
    /// work space: half [rows][4224], at a multiple of 16; may be missing
    pub conv: Option<Spot>,
    /// work space: f32 [rows][6][64], at a multiple of 4; may be missing
    pub gated: Option<Spot>,
    /// work space: half [up(rows, 16) / 16][6][18178], at a multiple of 16; may be missing
    pub wy: Option<Spot>,
    /// read and written: half [up(rows, 4) / 4][4][384], at a multiple of 16; may be missing. on card 0: its rows' heads, card by card
    pub mixed0: Option<Spot>,
    /// read and written: half [up(rows, 4) / 4][4][384], at a multiple of 16; may be missing
    pub mixed1: Option<Spot>,
    /// read and written: half [up(rows, 4) / 4][4][384], at a multiple of 16; may be missing
    pub mixed2: Option<Spot>,
    /// read and written: half [up(rows, 4) / 4][4][384], at a multiple of 16; may be missing
    pub mixed3: Option<Spot>,
    /// read: half [rows][768], at a multiple of 16; may be missing
    pub x: Option<Spot>,
    /// read: i32 [rows][10], at a multiple of 4; may be missing
    pub ids: Option<Spot>,
    /// read: f32 [rows][10], at a multiple of 4; may be missing
    pub gains: Option<Spot>,
    /// read: u8 [512][1024][384], at a multiple of 16; may be missing
    pub w1: Option<Spot>,
    /// read: u8 [512][1024][24], at a multiple of 16; may be missing
    pub s1: Option<Spot>,
    /// read: u8 [512][768][512], at a multiple of 16; may be missing
    pub w2: Option<Spot>,
    /// read: u8 [512][768][32], at a multiple of 16; may be missing
    pub s2: Option<Spot>,
    /// work space: half [rows][10][1024], at a multiple of 16; may be missing
    pub mid: Option<Spot>,
    /// read and written: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing. on card 0: its rows' sums of experts, card by card
    pub shares0: Option<Spot>,
    /// read and written: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing
    pub shares1: Option<Spot>,
    /// read and written: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing
    pub shares2: Option<Spot>,
    /// read and written: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing
    pub shares3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawNanoPassMix {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    slots: i32,
    banked: u64,
    projected: u64,
    taps: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    tail: u64,
    state: u64,
    conv: u64,
    gated: u64,
    wy: u64,
    mixed0: u64,
    mixed1: u64,
    mixed2: u64,
    mixed3: u64,
    x: u64,
    ids: u64,
    gains: u64,
    w1: u64,
    s1: u64,
    w2: u64,
    s2: u64,
    mid: u64,
    shares0: u64,
    shares1: u64,
    shares2: u64,
    shares3: u64,
}
const _: () = assert!(size_of::<RawNanoPassMix>() == 272 && std::mem::offset_of!(RawNanoPassMix, shares3) == 264);

impl NanoPassMix {
    pub const NAME: &'static str = "experts_nano_pass_mix";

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

    /// So many bytes `banked` has; none if the numbers make no size.
    pub fn banked_bytes() -> Option<u64> {
        bytes(32, &[whole(1), whole(4)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4632)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes() -> Option<u64> {
        bytes(16, &[whole(4224), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes() -> Option<u64> {
        bytes(16, &[whole(6)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(6)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(64)])
    }

    /// So many bytes `tail` has; none if the numbers make no size.
    pub fn tail_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(10), whole(3), whole(4224)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(10), whole(6), whole(128), whole(64)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4224)])
    }

    /// So many bytes `gated` has; none if the numbers make no size.
    pub fn gated_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6), whole(64)])
    }

    /// So many bytes `wy` has; none if the numbers make no size.
    pub fn wy_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(16)), whole(16)), whole(6), whole(18178)])
    }

    /// So many bytes `mixed0` has; none if the numbers make no size.
    pub fn mixed0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(4), whole(384)])
    }

    /// So many bytes `mixed1` has; none if the numbers make no size.
    pub fn mixed1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(4), whole(384)])
    }

    /// So many bytes `mixed2` has; none if the numbers make no size.
    pub fn mixed2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(4), whole(384)])
    }

    /// So many bytes `mixed3` has; none if the numbers make no size.
    pub fn mixed3_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(4), whole(384)])
    }

    /// So many bytes `x` has; none if the numbers make no size.
    pub fn x_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `w1` has; none if the numbers make no size.
    pub fn w1_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(1024), whole(384)])
    }

    /// So many bytes `s1` has; none if the numbers make no size.
    pub fn s1_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(1024), whole(24)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(768), whole(512)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(768), whole(32)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(10), whole(1024)])
    }

    /// So many bytes `shares0` has; none if the numbers make no size.
    pub fn shares0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(4), over(up(whole(rows), whole(4)), whole(4)), whole(768)])
    }

    /// So many bytes `shares1` has; none if the numbers make no size.
    pub fn shares1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(4), over(up(whole(rows), whole(4)), whole(4)), whole(768)])
    }

    /// So many bytes `shares2` has; none if the numbers make no size.
    pub fn shares2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(4), over(up(whole(rows), whole(4)), whole(4)), whole(768)])
    }

    /// So many bytes `shares3` has; none if the numbers make no size.
    pub fn shares3_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(4), over(up(whole(rows), whole(4)), whole(4)), whole(768)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 1..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.map_or(Ok(()), |spot| spot.takes("box0", Self::box0_bytes(self.cards, self.stride), 16))?;
        self.box1.map_or(Ok(()), |spot| spot.takes("box1", Self::box1_bytes(self.cards, self.stride), 16))?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 65..=4096)?;
        range("slots", &[self.slots], 1..=24)?;
        self.banked.map_or(Ok(()), |spot| spot.takes("banked", Self::banked_bytes(), 4))?;
        self.projected.map_or(Ok(()), |spot| spot.takes("projected", Self::projected_bytes(self.rows), 16))?;
        self.taps.map_or(Ok(()), |spot| spot.takes("taps", Self::taps_bytes(), 16))?;
        self.decay.map_or(Ok(()), |spot| spot.takes("decay", Self::decay_bytes(), 16))?;
        self.bias.map_or(Ok(()), |spot| spot.takes("bias", Self::bias_bytes(), 16))?;
        self.norm.map_or(Ok(()), |spot| spot.takes("norm", Self::norm_bytes(), 16))?;
        self.tail.map_or(Ok(()), |spot| spot.takes("tail", Self::tail_bytes(self.slots), 16))?;
        self.state.map_or(Ok(()), |spot| spot.takes("state", Self::state_bytes(self.slots), 4))?;
        self.conv.map_or(Ok(()), |spot| spot.takes("conv", Self::conv_bytes(self.rows), 16))?;
        self.gated.map_or(Ok(()), |spot| spot.takes("gated", Self::gated_bytes(self.rows), 4))?;
        self.wy.map_or(Ok(()), |spot| spot.takes("wy", Self::wy_bytes(self.rows), 16))?;
        self.mixed0.map_or(Ok(()), |spot| spot.takes("mixed0", Self::mixed0_bytes(self.rows), 16))?;
        self.mixed1.map_or(Ok(()), |spot| spot.takes("mixed1", Self::mixed1_bytes(self.rows), 16))?;
        self.mixed2.map_or(Ok(()), |spot| spot.takes("mixed2", Self::mixed2_bytes(self.rows), 16))?;
        self.mixed3.map_or(Ok(()), |spot| spot.takes("mixed3", Self::mixed3_bytes(self.rows), 16))?;
        self.x.map_or(Ok(()), |spot| spot.takes("x", Self::x_bytes(self.rows), 16))?;
        self.ids.map_or(Ok(()), |spot| spot.takes("ids", Self::ids_bytes(self.rows), 4))?;
        self.gains.map_or(Ok(()), |spot| spot.takes("gains", Self::gains_bytes(self.rows), 4))?;
        self.w1.map_or(Ok(()), |spot| spot.takes("w1", Self::w1_bytes(), 16))?;
        self.s1.map_or(Ok(()), |spot| spot.takes("s1", Self::s1_bytes(), 16))?;
        self.w2.map_or(Ok(()), |spot| spot.takes("w2", Self::w2_bytes(), 16))?;
        self.s2.map_or(Ok(()), |spot| spot.takes("s2", Self::s2_bytes(), 16))?;
        self.mid.map_or(Ok(()), |spot| spot.takes("mid", Self::mid_bytes(self.rows), 16))?;
        self.shares0.map_or(Ok(()), |spot| spot.takes("shares0", Self::shares0_bytes(self.rows), 16))?;
        self.shares1.map_or(Ok(()), |spot| spot.takes("shares1", Self::shares1_bytes(self.rows), 16))?;
        self.shares2.map_or(Ok(()), |spot| spot.takes("shares2", Self::shares2_bytes(self.rows), 16))?;
        self.shares3.map_or(Ok(()), |spot| spot.takes("shares3", Self::shares3_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.box0.map(|spot| (Use::InOut, "box0", spot.first(Self::box0_bytes(self.cards, self.stride)))),
            self.box1.map(|spot| (Use::InOut, "box1", spot.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            self.banked.map(|spot| (Use::In, "banked", spot.first(Self::banked_bytes()))),
            self.projected.map(|spot| (Use::In, "projected", spot.first(Self::projected_bytes(self.rows)))),
            self.taps.map(|spot| (Use::In, "taps", spot.first(Self::taps_bytes()))),
            self.decay.map(|spot| (Use::In, "decay", spot.first(Self::decay_bytes()))),
            self.bias.map(|spot| (Use::In, "bias", spot.first(Self::bias_bytes()))),
            self.norm.map(|spot| (Use::In, "norm", spot.first(Self::norm_bytes()))),
            self.tail.map(|spot| (Use::InOut, "tail", spot.first(Self::tail_bytes(self.slots)))),
            self.state.map(|spot| (Use::InOut, "state", spot.first(Self::state_bytes(self.slots)))),
            self.conv.map(|spot| (Use::Work, "conv", spot.first(Self::conv_bytes(self.rows)))),
            self.gated.map(|spot| (Use::Work, "gated", spot.first(Self::gated_bytes(self.rows)))),
            self.wy.map(|spot| (Use::Work, "wy", spot.first(Self::wy_bytes(self.rows)))),
            self.mixed0.map(|spot| (Use::InOut, "mixed0", spot.first(Self::mixed0_bytes(self.rows)))),
            self.mixed1.map(|spot| (Use::InOut, "mixed1", spot.first(Self::mixed1_bytes(self.rows)))),
            self.mixed2.map(|spot| (Use::InOut, "mixed2", spot.first(Self::mixed2_bytes(self.rows)))),
            self.mixed3.map(|spot| (Use::InOut, "mixed3", spot.first(Self::mixed3_bytes(self.rows)))),
            self.x.map(|spot| (Use::In, "x", spot.first(Self::x_bytes(self.rows)))),
            self.ids.map(|spot| (Use::In, "ids", spot.first(Self::ids_bytes(self.rows)))),
            self.gains.map(|spot| (Use::In, "gains", spot.first(Self::gains_bytes(self.rows)))),
            self.w1.map(|spot| (Use::In, "w1", spot.first(Self::w1_bytes()))),
            self.s1.map(|spot| (Use::In, "s1", spot.first(Self::s1_bytes()))),
            self.w2.map(|spot| (Use::In, "w2", spot.first(Self::w2_bytes()))),
            self.s2.map(|spot| (Use::In, "s2", spot.first(Self::s2_bytes()))),
            self.mid.map(|spot| (Use::Work, "mid", spot.first(Self::mid_bytes(self.rows)))),
            self.shares0.map(|spot| (Use::InOut, "shares0", spot.first(Self::shares0_bytes(self.rows)))),
            self.shares1.map(|spot| (Use::InOut, "shares1", spot.first(Self::shares1_bytes(self.rows)))),
            self.shares2.map(|spot| (Use::InOut, "shares2", spot.first(Self::shares2_bytes(self.rows)))),
            self.shares3.map(|spot| (Use::InOut, "shares3", spot.first(Self::shares3_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoPassMix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoPassMix {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: self.box0.map_or(Ok(0), |spot| ground.address(spot))?,
            box1: self.box1.map_or(Ok(0), |spot| ground.address(spot))?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            slots: self.slots,
            banked: self.banked.map_or(Ok(0), |spot| ground.address(spot))?,
            projected: self.projected.map_or(Ok(0), |spot| ground.address(spot))?,
            taps: self.taps.map_or(Ok(0), |spot| ground.address(spot))?,
            decay: self.decay.map_or(Ok(0), |spot| ground.address(spot))?,
            bias: self.bias.map_or(Ok(0), |spot| ground.address(spot))?,
            norm: self.norm.map_or(Ok(0), |spot| ground.address(spot))?,
            tail: self.tail.map_or(Ok(0), |spot| ground.address(spot))?,
            state: self.state.map_or(Ok(0), |spot| ground.address(spot))?,
            conv: self.conv.map_or(Ok(0), |spot| ground.address(spot))?,
            gated: self.gated.map_or(Ok(0), |spot| ground.address(spot))?,
            wy: self.wy.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed0: self.mixed0.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed1: self.mixed1.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed2: self.mixed2.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed3: self.mixed3.map_or(Ok(0), |spot| ground.address(spot))?,
            x: self.x.map_or(Ok(0), |spot| ground.address(spot))?,
            ids: self.ids.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: self.gains.map_or(Ok(0), |spot| ground.address(spot))?,
            w1: self.w1.map_or(Ok(0), |spot| ground.address(spot))?,
            s1: self.s1.map_or(Ok(0), |spot| ground.address(spot))?,
            w2: self.w2.map_or(Ok(0), |spot| ground.address(spot))?,
            s2: self.s2.map_or(Ok(0), |spot| ground.address(spot))?,
            mid: self.mid.map_or(Ok(0), |spot| ground.address(spot))?,
            shares0: self.shares0.map_or(Ok(0), |spot| ground.address(spot))?,
            shares1: self.shares1.map_or(Ok(0), |spot| ground.address(spot))?,
            shares2: self.shares2.map_or(Ok(0), |spot| ground.address(spot))?,
            shares3: self.shares3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_pass_mix)(&raw, queue) }, of.why)
    }
}

/// Nano TP4 prompt, both MXFP4 projections in groups of 48
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoRead {
    /// 65..=4096
    pub rows: i32,
    /// read: half [rows][768], at a multiple of 16
    pub x: Spot,
    /// read: i32 [rows][10], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [rows][10], at a multiple of 4
    pub gains: Spot,
    /// read: u8 [512][1024][384], at a multiple of 16
    pub w1: Spot,
    /// read: u8 [512][1024][24], at a multiple of 16
    pub s1: Spot,
    /// read: u8 [512][768][512], at a multiple of 16
    pub w2: Spot,
    /// read: u8 [512][768][32], at a multiple of 16
    pub s2: Spot,
    /// work space: half [rows][10][1024], at a multiple of 16
    pub mid: Spot,
    /// written: half [rows][768], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoRead {
    rows: i32,
    x: u64,
    ids: u64,
    gains: u64,
    w1: u64,
    s1: u64,
    w2: u64,
    s2: u64,
    mid: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoRead>() == 80 && std::mem::offset_of!(RawNanoRead, output) == 72);

impl NanoRead {
    pub const NAME: &'static str = "experts_nano_read";

    /// So many bytes `x` has; none if the numbers make no size.
    pub fn x_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `w1` has; none if the numbers make no size.
    pub fn w1_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(1024), whole(384)])
    }

    /// So many bytes `s1` has; none if the numbers make no size.
    pub fn s1_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(1024), whole(24)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(768), whole(512)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(768), whole(32)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(10), whole(1024)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 65..=4096)?;
        self.x.takes("x", Self::x_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.w1.takes("w1", Self::w1_bytes(), 16)?;
        self.s1.takes("s1", Self::s1_bytes(), 16)?;
        self.w2.takes("w2", Self::w2_bytes(), 16)?;
        self.s2.takes("s2", Self::s2_bytes(), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "x", self.x.first(Self::x_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::In, "w1", self.w1.first(Self::w1_bytes())),
            (Use::In, "s1", self.s1.first(Self::s1_bytes())),
            (Use::In, "w2", self.w2.first(Self::w2_bytes())),
            (Use::In, "s2", self.s2.first(Self::s2_bytes())),
            (Use::Work, "mid", self.mid.first(Self::mid_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoRead {
            rows: self.rows,
            x: ground.address(self.x)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
            w1: ground.address(self.w1)?,
            s1: ground.address(self.s1)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read)(&raw, queue) }, of.why)
    }
}

/// Six of 384 or three of 128 with correction only at selection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankSlots {
    /// 1..=4092
    pub rows: i32,
    /// 128..=384
    pub count: i32,
    /// 3..=6
    pub picks: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [count][5120][2], at a multiple of 16
    pub router: Spot,
    /// read: f32 [count], at a multiple of 4
    pub bias: Spot,
    /// written: f32 [rows][picks], at a multiple of 4
    pub gains: Spot,
    /// written: i32 [rows * picks], at a multiple of 4
    pub perm: Spot,
    /// written: i32 [rows * picks], at a multiple of 4
    pub ids: Spot,
    /// written: i32 [(rows * picks) + 1], at a multiple of 4
    pub offsets: Spot,
    /// read: u8 [rows], at a multiple of 1; may be missing. 1: a picture's row, chosen with picture_bias; without it all rows are words
    pub kinds: Option<Spot>,
    /// read: f32 [count], at a multiple of 4; may be missing
    pub picture_bias: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawRankSlots {
    rows: i32,
    count: i32,
    picks: i32,
    hidden: u64,
    router: u64,
    bias: u64,
    gains: u64,
    perm: u64,
    ids: u64,
    offsets: u64,
    kinds: u64,
    picture_bias: u64,
}
const _: () = assert!(size_of::<RawRankSlots>() == 88 && std::mem::offset_of!(RawRankSlots, picture_bias) == 80);

impl RankSlots {
    pub const NAME: &'static str = "experts_rank_slots";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes(count: i32) -> Option<u64> {
        bytes(8, &[whole(count), whole(5120), whole(2)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(count: i32) -> Option<u64> {
        bytes(32, &[whole(count)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32, picks: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(picks)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32, picks: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(picks))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32, picks: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(picks))])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32, picks: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(picks)), whole(1))])
    }

    /// So many bytes `kinds` has; none if the numbers make no size.
    pub fn kinds_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `picture_bias` has; none if the numbers make no size.
    pub fn picture_bias_bytes(count: i32) -> Option<u64> {
        bytes(32, &[whole(count)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("count", &[self.count], 128..=384)?;
        range("picks", &[self.picks], 3..=6)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(self.count), 16)?;
        self.bias.takes("bias", Self::bias_bytes(self.count), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows, self.picks), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows, self.picks), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows, self.picks), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows, self.picks), 4)?;
        self.kinds.map_or(Ok(()), |spot| spot.takes("kinds", Self::kinds_bytes(self.rows), 1))?;
        self.picture_bias.map_or(Ok(()), |spot| spot.takes("picture_bias", Self::picture_bias_bytes(self.count), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "router", self.router.first(Self::router_bytes(self.count)))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes(self.count)))),
            Some((Use::Out, "gains", self.gains.first(Self::gains_bytes(self.rows, self.picks)))),
            Some((Use::Out, "perm", self.perm.first(Self::perm_bytes(self.rows, self.picks)))),
            Some((Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows, self.picks)))),
            Some((Use::Out, "offsets", self.offsets.first(Self::offsets_bytes(self.rows, self.picks)))),
            self.kinds.map(|spot| (Use::In, "kinds", spot.first(Self::kinds_bytes(self.rows)))),
            self.picture_bias.map(|spot| (Use::In, "picture_bias", spot.first(Self::picture_bias_bytes(self.count)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRankSlots> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRankSlots {
            rows: self.rows,
            count: self.count,
            picks: self.picks,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            bias: ground.address(self.bias)?,
            gains: ground.address(self.gains)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            offsets: ground.address(self.offsets)?,
            kinds: self.kinds.map_or(Ok(0), |spot| ground.address(spot))?,
            picture_bias: self.picture_bias.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.rank_slots)(&raw, queue) }, of.why)
    }
}

/// Rank share of routed and shared experts, followed by links.sum
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bank {
    /// 1..=4092
    pub rows: i32,
    /// 3..=6
    pub picks: i32,
    /// 0..=3
    pub rank: i32,
    /// 128..=384. 128 drafter or 384 target
    pub count: i32,
    /// 1..=11000000. matrix bytes / 256, may exceed 2 GiB
    pub blocks: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: f32 [rows][picks], at a multiple of 4
    pub gains: Spot,
    /// read: i32 [rows * picks], at a multiple of 4
    pub perm: Spot,
    /// read: i32 [rows * picks], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [(rows * picks) + 1], at a multiple of 4
    pub offsets: Spot,
    /// read: i32 [count][4], at a multiple of 4; may be missing
    pub lines: Option<Spot>,
    /// read: u8 [blocks][256], at a multiple of 16
    pub matrix: Spot,
    /// read: u8 [count][1152][2720], at a multiple of 8; may be missing. as six_moe has them: all codes, then all scales
    pub up: Option<Spot>,
    /// read: u8 [count][5120][306], at a multiple of 8; may be missing. as six_moe has them
    pub down: Option<Spot>,
    /// work space: f32 [rows][8192], at a multiple of 4
    pub temp: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub partial: Spot,
}

#[repr(C)]
pub(crate) struct RawBank {
    rows: i32,
    picks: i32,
    rank: i32,
    count: i32,
    blocks: i32,
    hidden: u64,
    gains: u64,
    perm: u64,
    ids: u64,
    offsets: u64,
    lines: u64,
    matrix: u64,
    up: u64,
    down: u64,
    temp: u64,
    partial: u64,
}
const _: () = assert!(size_of::<RawBank>() == 112 && std::mem::offset_of!(RawBank, partial) == 104);

impl Bank {
    pub const NAME: &'static str = "experts_bank";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32, picks: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(picks)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32, picks: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(picks))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32, picks: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(picks))])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32, picks: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(picks)), whole(1))])
    }

    /// So many bytes `lines` has; none if the numbers make no size.
    pub fn lines_bytes(count: i32) -> Option<u64> {
        bytes(32, &[whole(count), whole(4)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(blocks: i32) -> Option<u64> {
        bytes(8, &[whole(blocks), whole(256)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes(count: i32) -> Option<u64> {
        bytes(8, &[whole(count), whole(1152), whole(2720)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes(count: i32) -> Option<u64> {
        bytes(8, &[whole(count), whole(5120), whole(306)])
    }

    /// So many bytes `temp` has; none if the numbers make no size.
    pub fn temp_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8192)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("picks", &[self.picks], 3..=6)?;
        range("rank", &[self.rank], 0..=3)?;
        range("count", &[self.count], 128..=384)?;
        range("blocks", &[self.blocks], 1..=11000000)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows, self.picks), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows, self.picks), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows, self.picks), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows, self.picks), 4)?;
        self.lines.map_or(Ok(()), |spot| spot.takes("lines", Self::lines_bytes(self.count), 4))?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.blocks), 16)?;
        self.up.map_or(Ok(()), |spot| spot.takes("up", Self::up_bytes(self.count), 8))?;
        self.down.map_or(Ok(()), |spot| spot.takes("down", Self::down_bytes(self.count), 8))?;
        self.temp.takes("temp", Self::temp_bytes(self.rows), 4)?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows, self.picks)))),
            Some((Use::In, "perm", self.perm.first(Self::perm_bytes(self.rows, self.picks)))),
            Some((Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows, self.picks)))),
            Some((Use::In, "offsets", self.offsets.first(Self::offsets_bytes(self.rows, self.picks)))),
            self.lines.map(|spot| (Use::In, "lines", spot.first(Self::lines_bytes(self.count)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.blocks)))),
            self.up.map(|spot| (Use::In, "up", spot.first(Self::up_bytes(self.count)))),
            self.down.map(|spot| (Use::In, "down", spot.first(Self::down_bytes(self.count)))),
            Some((Use::Work, "temp", self.temp.first(Self::temp_bytes(self.rows)))),
            Some((Use::Out, "partial", self.partial.first(Self::partial_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBank> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBank {
            rows: self.rows,
            picks: self.picks,
            rank: self.rank,
            count: self.count,
            blocks: self.blocks,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            offsets: ground.address(self.offsets)?,
            lines: self.lines.map_or(Ok(0), |spot| ground.address(spot))?,
            matrix: ground.address(self.matrix)?,
            up: self.up.map_or(Ok(0), |spot| ground.address(spot))?,
            down: self.down.map_or(Ok(0), |spot| ground.address(spot))?,
            temp: ground.address(self.temp)?,
            partial: ground.address(self.partial)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.bank)(&raw, queue) }, of.why)
    }
}

/// Router, choice, plan and experts of a round in one launch, and the coefficients that links.six_settle left
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SixMoe {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=6
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [384][5120][2], at a multiple of 16
    pub router: Spot,
    /// read: f32 [384], at a multiple of 16
    pub bias: Spot,
    /// read: f32 [6][80][32], at a multiple of 16
    pub sums: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub half: Spot,
    /// written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: u8 [384][1152][2560], at a multiple of 8
    pub up: Spot,
    /// read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh
    pub up_scale: Spot,
    /// read: u8 [384][5120][288], at a multiple of 8
    pub down: Spot,
    /// read: u64 [384][160][32], at a multiple of 8
    pub down_scale: Spot,
    /// read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up, in planes as attention.latent_query has them
    pub codes0: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high0: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [576][2560], at a multiple of 16
    pub codes1: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high1: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale1: Spot,
    /// read: u32 [160][18][32][4], at a multiple of 16. its third matrix
    pub low: Spot,
    /// read: f32 [160][18][32][2], at a multiple of 8. step * 2^130, offset
    pub step: Spot,
    /// read: u32 [160][18][32], at a multiple of 4
    pub top: Spot,
    /// written: f32 [5][6][384], at a multiple of 16. of a fifth of the places each
    pub scores: Spot,
    /// written: f32 [rows][6], at a multiple of 4
    pub weights: Spot,
    /// written: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// written: u32 [37][4], at a multiple of 16. the shared expert, then the chosen ones, ascending; how one is written: six.cu, Job
    pub jobs: Spot,
    /// read and written: u32 [64], at a multiple of 4. zero before and after
    pub work: Spot,
    /// written: half [42][1152], at a multiple of 4. a route's 576 gates, then what they pass on, in the jobs' order; from 36 on the shared expert's rows
    pub middle: Spot,
    /// written: half [rows * 6][5120], at a multiple of 4. not yet weighted
    pub routes: Spot,
    /// written: half [rows][5120], at a multiple of 4
    pub shared: Spot,
}

#[repr(C)]
pub(crate) struct RawSixMoe {
    status: u64,
    rows: i32,
    hidden: u64,
    router: u64,
    bias: u64,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
    up: u64,
    up_scale: u64,
    down: u64,
    down_scale: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    low: u64,
    step: u64,
    top: u64,
    scores: u64,
    weights: u64,
    ids: u64,
    jobs: u64,
    work: u64,
    middle: u64,
    routes: u64,
    shared: u64,
}
const _: () = assert!(size_of::<RawSixMoe>() == 240 && std::mem::offset_of!(RawSixMoe, shared) == 232);

impl SixMoe {
    pub const NAME: &'static str = "experts_six_moe";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(2)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(1152), whole(2560)])
    }

    /// So many bytes `up_scale` has; none if the numbers make no size.
    pub fn up_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(36), whole(8), whole(32)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(288)])
    }

    /// So many bytes `down_scale` has; none if the numbers make no size.
    pub fn down_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(160), whole(32)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(4)])
    }

    /// So many bytes `step` has; none if the numbers make no size.
    pub fn step_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(2)])
    }

    /// So many bytes `top` has; none if the numbers make no size.
    pub fn top_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(6), whole(384)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `jobs` has; none if the numbers make no size.
    pub fn jobs_bytes() -> Option<u64> {
        bytes(32, &[whole(37), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(64)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes() -> Option<u64> {
        bytes(16, &[whole(42), whole(1152)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=6)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.half.takes("half", Self::half_bytes(), 256)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.up.takes("up", Self::up_bytes(), 8)?;
        self.up_scale.takes("up_scale", Self::up_scale_bytes(), 8)?;
        self.down.takes("down", Self::down_bytes(), 8)?;
        self.down_scale.takes("down_scale", Self::down_scale_bytes(), 8)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.high1.takes("high1", Self::high1_bytes(), 16)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.step.takes("step", Self::step_bytes(), 8)?;
        self.top.takes("top", Self::top_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.jobs.takes("jobs", Self::jobs_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 4)?;
        self.middle.takes("middle", Self::middle_bytes(), 4)?;
        self.routes.takes("routes", Self::routes_bytes(self.rows), 4)?;
        self.shared.takes("shared", Self::shared_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "sums", self.sums.first(Self::sums_bytes())),
            (Use::In, "half", self.half.first(Self::half_bytes())),
            (Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::In, "up_scale", self.up_scale.first(Self::up_scale_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "down_scale", self.down_scale.first(Self::down_scale_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::In, "codes1", self.codes1.first(Self::codes1_bytes())),
            (Use::In, "high1", self.high1.first(Self::high1_bytes())),
            (Use::In, "scale1", self.scale1.first(Self::scale1_bytes())),
            (Use::In, "low", self.low.first(Self::low_bytes())),
            (Use::In, "step", self.step.first(Self::step_bytes())),
            (Use::In, "top", self.top.first(Self::top_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "jobs", self.jobs.first(Self::jobs_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::Out, "middle", self.middle.first(Self::middle_bytes())),
            (Use::Out, "routes", self.routes.first(Self::routes_bytes(self.rows))),
            (Use::Out, "shared", self.shared.first(Self::shared_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSixMoe> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSixMoe {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            bias: ground.address(self.bias)?,
            sums: ground.address(self.sums)?,
            half: ground.address(self.half)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            up: ground.address(self.up)?,
            up_scale: ground.address(self.up_scale)?,
            down: ground.address(self.down)?,
            down_scale: ground.address(self.down_scale)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            high1: ground.address(self.high1)?,
            scale1: ground.address(self.scale1)?,
            low: ground.address(self.low)?,
            step: ground.address(self.step)?,
            top: ground.address(self.top)?,
            scores: ground.address(self.scores)?,
            weights: ground.address(self.weights)?,
            ids: ground.address(self.ids)?,
            jobs: ground.address(self.jobs)?,
            work: ground.address(self.work)?,
            middle: ground.address(self.middle)?,
            routes: ground.address(self.routes)?,
            shared: ground.address(self.shared)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.six_moe)(&raw, queue) }, of.why)
    }
}

/// The coefficients that links.six_settle left, where no other launch takes them along
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SixBalance {
    /// 1..=6
    pub rows: i32,
    /// read: f32 [6][80][32], at a multiple of 16
    pub sums: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub half: Spot,
    /// written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
}

#[repr(C)]
pub(crate) struct RawSixBalance {
    rows: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawSixBalance>() == 40 && std::mem::offset_of!(RawSixBalance, mix) == 32);

impl SixBalance {
    pub const NAME: &'static str = "experts_six_balance";

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.half.takes("half", Self::half_bytes(), 256)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "sums", self.sums.first(Self::sums_bytes())),
            (Use::In, "half", self.half.first(Self::half_bytes())),
            (Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSixBalance> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSixBalance {
            rows: self.rows,
            sums: ground.address(self.sums)?,
            half: ground.address(self.half)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.six_balance)(&raw, queue) }, of.why)
    }
}

/// Router, choice, plan and experts of a multi-chat round of up to eight rows in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightMoe {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [384][5120][2], at a multiple of 16
    pub router: Spot,
    /// read: f32 [384], at a multiple of 16
    pub bias: Spot,
    /// read: f32 [8][80][32], at a multiple of 16
    pub sums: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub half: Spot,
    /// written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: u8 [384][1152][2560], at a multiple of 8
    pub up: Spot,
    /// read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh
    pub up_scale: Spot,
    /// read: u8 [384][5120][288], at a multiple of 8
    pub down: Spot,
    /// read: u64 [384][160][32], at a multiple of 8
    pub down_scale: Spot,
    /// read: u8 [576][2560], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high0: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [576][2560], at a multiple of 16
    pub codes1: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high1: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale1: Spot,
    /// read: u32 [160][18][32][4], at a multiple of 16
    pub low: Spot,
    /// read: f32 [160][18][32][2], at a multiple of 8
    pub step: Spot,
    /// read: u32 [160][18][32], at a multiple of 4
    pub top: Spot,
    /// written: f32 [5][8][384], at a multiple of 16
    pub scores: Spot,
    /// written: f32 [rows][6], at a multiple of 4
    pub weights: Spot,
    /// written: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// written: u32 [49][4], at a multiple of 16
    pub jobs: Spot,
    /// read and written: u32 [64], at a multiple of 4
    pub work: Spot,
    /// written: half [56][1152], at a multiple of 4
    pub middle: Spot,
    /// written: half [rows * 6][5120], at a multiple of 4
    pub routes: Spot,
    /// written: half [rows][5120], at a multiple of 4
    pub shared: Spot,
}

#[repr(C)]
pub(crate) struct RawEightMoe {
    status: u64,
    rows: i32,
    hidden: u64,
    router: u64,
    bias: u64,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
    up: u64,
    up_scale: u64,
    down: u64,
    down_scale: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    low: u64,
    step: u64,
    top: u64,
    scores: u64,
    weights: u64,
    ids: u64,
    jobs: u64,
    work: u64,
    middle: u64,
    routes: u64,
    shared: u64,
}
const _: () = assert!(size_of::<RawEightMoe>() == 240 && std::mem::offset_of!(RawEightMoe, shared) == 232);

impl EightMoe {
    pub const NAME: &'static str = "experts_eight_moe";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(2)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(1152), whole(2560)])
    }

    /// So many bytes `up_scale` has; none if the numbers make no size.
    pub fn up_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(36), whole(8), whole(32)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(288)])
    }

    /// So many bytes `down_scale` has; none if the numbers make no size.
    pub fn down_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(160), whole(32)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(4)])
    }

    /// So many bytes `step` has; none if the numbers make no size.
    pub fn step_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(2)])
    }

    /// So many bytes `top` has; none if the numbers make no size.
    pub fn top_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(8), whole(384)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `jobs` has; none if the numbers make no size.
    pub fn jobs_bytes() -> Option<u64> {
        bytes(32, &[whole(49), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(64)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes() -> Option<u64> {
        bytes(16, &[whole(56), whole(1152)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.half.takes("half", Self::half_bytes(), 256)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.up.takes("up", Self::up_bytes(), 8)?;
        self.up_scale.takes("up_scale", Self::up_scale_bytes(), 8)?;
        self.down.takes("down", Self::down_bytes(), 8)?;
        self.down_scale.takes("down_scale", Self::down_scale_bytes(), 8)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.high1.takes("high1", Self::high1_bytes(), 16)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.step.takes("step", Self::step_bytes(), 8)?;
        self.top.takes("top", Self::top_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.jobs.takes("jobs", Self::jobs_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 4)?;
        self.middle.takes("middle", Self::middle_bytes(), 4)?;
        self.routes.takes("routes", Self::routes_bytes(self.rows), 4)?;
        self.shared.takes("shared", Self::shared_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "sums", self.sums.first(Self::sums_bytes())),
            (Use::In, "half", self.half.first(Self::half_bytes())),
            (Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::In, "up_scale", self.up_scale.first(Self::up_scale_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "down_scale", self.down_scale.first(Self::down_scale_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::In, "codes1", self.codes1.first(Self::codes1_bytes())),
            (Use::In, "high1", self.high1.first(Self::high1_bytes())),
            (Use::In, "scale1", self.scale1.first(Self::scale1_bytes())),
            (Use::In, "low", self.low.first(Self::low_bytes())),
            (Use::In, "step", self.step.first(Self::step_bytes())),
            (Use::In, "top", self.top.first(Self::top_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "jobs", self.jobs.first(Self::jobs_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::Out, "middle", self.middle.first(Self::middle_bytes())),
            (Use::Out, "routes", self.routes.first(Self::routes_bytes(self.rows))),
            (Use::Out, "shared", self.shared.first(Self::shared_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightMoe> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightMoe {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            bias: ground.address(self.bias)?,
            sums: ground.address(self.sums)?,
            half: ground.address(self.half)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            up: ground.address(self.up)?,
            up_scale: ground.address(self.up_scale)?,
            down: ground.address(self.down)?,
            down_scale: ground.address(self.down_scale)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            high1: ground.address(self.high1)?,
            scale1: ground.address(self.scale1)?,
            low: ground.address(self.low)?,
            step: ground.address(self.step)?,
            top: ground.address(self.top)?,
            scores: ground.address(self.scores)?,
            weights: ground.address(self.weights)?,
            ids: ground.address(self.ids)?,
            jobs: ground.address(self.jobs)?,
            work: ground.address(self.work)?,
            middle: ground.address(self.middle)?,
            routes: ground.address(self.routes)?,
            shared: ground.address(self.shared)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_moe)(&raw, queue) }, of.why)
    }
}

/// The coefficients that links.eight_settle left, for up to eight rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightBalance {
    /// 1..=8
    pub rows: i32,
    /// read: f32 [8][80][32], at a multiple of 16
    pub sums: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub half: Spot,
    /// written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
}

#[repr(C)]
pub(crate) struct RawEightBalance {
    rows: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawEightBalance>() == 40 && std::mem::offset_of!(RawEightBalance, mix) == 32);

impl EightBalance {
    pub const NAME: &'static str = "experts_eight_balance";

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.half.takes("half", Self::half_bytes(), 256)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "sums", self.sums.first(Self::sums_bytes())),
            (Use::In, "half", self.half.first(Self::half_bytes())),
            (Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightBalance> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightBalance {
            rows: self.rows,
            sums: ground.address(self.sums)?,
            half: ground.address(self.half)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_balance)(&raw, queue) }, of.why)
    }
}

/// DeepSeek read, 32 or 40 rows per tile, unweighted routes
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashRead {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// read: u8 [384][1152][2560], at a multiple of 8
    pub gate: Spot,
    /// read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh
    pub gate_scale: Spot,
    /// read: u8 [384][5120][288], at a multiple of 8
    pub down: Spot,
    /// read: u64 [384][160][32], at a multiple of 8
    pub down_scale: Spot,
    /// written: u32 [1153][4], at a multiple of 16
    pub plan: Spot,
    /// written: u16 [rows][6], at a multiple of 16
    pub order: Spot,
    /// written: half [rows * 6][576], at a multiple of 16
    pub mid: Spot,
    /// written: half [rows * 6][5120], at a multiple of 8
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashRead {
    status: u64,
    rows: i32,
    hidden: u64,
    ids: u64,
    gate: u64,
    gate_scale: u64,
    down: u64,
    down_scale: u64,
    plan: u64,
    order: u64,
    mid: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFlashRead>() == 96 && std::mem::offset_of!(RawFlashRead, output) == 88);

impl FlashRead {
    pub const NAME: &'static str = "experts_flash_read";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(1152), whole(2560)])
    }

    /// So many bytes `gate_scale` has; none if the numbers make no size.
    pub fn gate_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(36), whole(8), whole(32)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(288)])
    }

    /// So many bytes `down_scale` has; none if the numbers make no size.
    pub fn down_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(160), whole(32)])
    }

    /// So many bytes `plan` has; none if the numbers make no size.
    pub fn plan_bytes() -> Option<u64> {
        bytes(32, &[whole(1153), whole(4)])
    }

    /// So many bytes `order` has; none if the numbers make no size.
    pub fn order_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(576)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 7..=4092)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gate.takes("gate", Self::gate_bytes(), 8)?;
        self.gate_scale.takes("gate_scale", Self::gate_scale_bytes(), 8)?;
        self.down.takes("down", Self::down_bytes(), 8)?;
        self.down_scale.takes("down_scale", Self::down_scale_bytes(), 8)?;
        self.plan.takes("plan", Self::plan_bytes(), 16)?;
        self.order.takes("order", Self::order_bytes(self.rows), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes())),
            (Use::In, "gate_scale", self.gate_scale.first(Self::gate_scale_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "down_scale", self.down_scale.first(Self::down_scale_bytes())),
            (Use::Out, "plan", self.plan.first(Self::plan_bytes())),
            (Use::Out, "order", self.order.first(Self::order_bytes(self.rows))),
            (Use::Out, "mid", self.mid.first(Self::mid_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashRead {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            ids: ground.address(self.ids)?,
            gate: ground.address(self.gate)?,
            gate_scale: ground.address(self.gate_scale)?,
            down: ground.address(self.down)?,
            down_scale: ground.address(self.down_scale)?,
            plan: ground.address(self.plan)?,
            order: ground.address(self.order)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_read)(&raw, queue) }, of.why)
    }
}

/// Restore the third matrix in output-major order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashThird {
    /// read: u32 [160][18][32][4], at a multiple of 16
    pub low: Spot,
    /// read: f32 [160][18][32][2], at a multiple of 8
    pub scale: Spot,
    /// read: u32 [160][18][32], at a multiple of 4
    pub top: Spot,
    /// written: half [5120][576], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashThird {
    low: u64,
    scale: u64,
    top: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFlashThird>() == 32 && std::mem::offset_of!(RawFlashThird, output) == 24);

impl FlashThird {
    pub const NAME: &'static str = "experts_flash_third";

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(4)])
    }

    /// So many bytes `scale` has; none if the numbers make no size.
    pub fn scale_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(2)])
    }

    /// So many bytes `top` has; none if the numbers make no size.
    pub fn top_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(5120), whole(576)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.scale.takes("scale", Self::scale_bytes(), 8)?;
        self.top.takes("top", Self::top_bytes(), 4)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "low", self.low.first(Self::low_bytes())),
            (Use::In, "scale", self.scale.first(Self::scale_bytes())),
            (Use::In, "top", self.top.first(Self::top_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashThird> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashThird {
            low: ground.address(self.low)?,
            scale: ground.address(self.scale)?,
            top: ground.address(self.top)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_third)(&raw, queue) }, of.why)
    }
}

/// Clipped SwiGLU on the paired shared projection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashAct {
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][1152], at a multiple of 16
    pub middle: Spot,
    /// written: half [rows][576], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashAct {
    rows: i32,
    middle: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFlashAct>() == 24 && std::mem::offset_of!(RawFlashAct, output) == 16);

impl FlashAct {
    pub const NAME: &'static str = "experts_flash_act";

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1152)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(576)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "middle", self.middle.first(Self::middle_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashAct> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashAct {
            rows: self.rows,
            middle: ground.address(self.middle)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_act)(&raw, queue) }, of.why)
    }
}

/// Weight the six routes, round once, add the shared part and round again
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashJoin {
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows * 6][5120], at a multiple of 8
    pub routes: Spot,
    /// read: f32 [rows][6], at a multiple of 4
    pub gains: Spot,
    /// read: half [rows][5120], at a multiple of 8
    pub shared: Spot,
    /// written: half [rows][5120], at a multiple of 8
    pub output: Spot,
    /// read: i32 [rows][6], at a multiple of 4; may be missing
    pub ids: Option<Spot>,
    /// read: i32 [384], at a multiple of 4; may be missing. when present, routes with places[id] < 0 are skipped (computed by EXL3)
    pub places: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawFlashJoin {
    rows: i32,
    routes: u64,
    gains: u64,
    shared: u64,
    output: u64,
    ids: u64,
    places: u64,
}
const _: () = assert!(size_of::<RawFlashJoin>() == 56 && std::mem::offset_of!(RawFlashJoin, places) == 48);

impl FlashJoin {
    pub const NAME: &'static str = "experts_flash_join";

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.routes.takes("routes", Self::routes_bytes(self.rows), 8)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.shared.takes("shared", Self::shared_bytes(self.rows), 8)?;
        self.output.takes("output", Self::output_bytes(self.rows), 8)?;
        self.ids.map_or(Ok(()), |spot| spot.takes("ids", Self::ids_bytes(self.rows), 4))?;
        self.places.map_or(Ok(()), |spot| spot.takes("places", Self::places_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "routes", self.routes.first(Self::routes_bytes(self.rows)))),
            Some((Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::In, "shared", self.shared.first(Self::shared_bytes(self.rows)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows)))),
            self.ids.map(|spot| (Use::In, "ids", spot.first(Self::ids_bytes(self.rows)))),
            self.places.map(|spot| (Use::In, "places", spot.first(Self::places_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashJoin> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashJoin {
            rows: self.rows,
            routes: ground.address(self.routes)?,
            gains: ground.address(self.gains)?,
            shared: ground.address(self.shared)?,
            output: ground.address(self.output)?,
            ids: self.ids.map_or(Ok(0), |spot| ground.address(spot))?,
            places: self.places.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_join)(&raw, queue) }, of.why)
    }
}

/// Join the six routes and the shared part directly into the receivers' slots
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashJoinPost {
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
    /// read: half [rows * 6][5120], at a multiple of 8
    pub routes: Spot,
    /// read: f32 [rows][6], at a multiple of 4
    pub gains: Spot,
    /// read: half [rows][5120], at a multiple of 8
    pub shared: Spot,
    /// written: half [up(rows, 4) / 4][5120], at a multiple of 16
    pub output: Spot,
    /// read: i32 [rows][6], at a multiple of 4; may be missing
    pub ids: Option<Spot>,
    /// read: i32 [384], at a multiple of 4; may be missing. when present, routes with places[id] < 0 are skipped (computed by EXL3)
    pub places: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawFlashJoinPost {
    rows: i32,
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    routes: u64,
    gains: u64,
    shared: u64,
    output: u64,
    ids: u64,
    places: u64,
}
const _: () = assert!(size_of::<RawFlashJoinPost>() == 96 && std::mem::offset_of!(RawFlashJoinPost, places) == 88);

impl FlashJoinPost {
    pub const NAME: &'static str = "experts_flash_join_post";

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

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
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
        self.routes.takes("routes", Self::routes_bytes(self.rows), 8)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.shared.takes("shared", Self::shared_bytes(self.rows), 8)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        self.ids.map_or(Ok(()), |spot| spot.takes("ids", Self::ids_bytes(self.rows), 4))?;
        self.places.map_or(Ok(()), |spot| spot.takes("places", Self::places_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.stride)))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.stride)))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.stride)))),
            Some((Use::In, "routes", self.routes.first(Self::routes_bytes(self.rows)))),
            Some((Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::In, "shared", self.shared.first(Self::shared_bytes(self.rows)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows)))),
            self.ids.map(|spot| (Use::In, "ids", spot.first(Self::ids_bytes(self.rows)))),
            self.places.map(|spot| (Use::In, "places", spot.first(Self::places_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashJoinPost> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashJoinPost {
            rows: self.rows,
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            routes: ground.address(self.routes)?,
            gains: ground.address(self.gains)?,
            shared: ground.address(self.shared)?,
            output: ground.address(self.output)?,
            ids: self.ids.map_or(Ok(0), |spot| ground.address(spot))?,
            places: self.places.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_join_post)(&raw, queue) }, of.why)
    }
}

/// Group the winning slots and compute this rank's shared expert inputs
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenRoute {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub router: Spot,
    /// read: half [512 / cards][2048], at a multiple of 16
    pub gate: Spot,
    /// read: half [512 / cards][2048], at a multiple of 16
    pub up: Spot,
    /// read: half [2048], at a multiple of 16
    pub bypass: Spot,
    /// written: half [rows][512 / cards], at a multiple of 16
    pub middle: Spot,
    /// written: f32 [rows], at a multiple of 4
    pub gain: Spot,
    /// written: f32 [rows][8], at a multiple of 4
    pub weights: Spot,
    /// written: i32 [rows * 8], at a multiple of 4
    pub perm: Spot,
    /// written: i32 [rows * 8], at a multiple of 4
    pub ids: Spot,
    /// written: i32 [(rows * 8) + 1], at a multiple of 4
    pub offsets: Spot,
    /// work space: f32 [rows][256], at a multiple of 4
    pub scores: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenRoute {
    rank: i32,
    cards: i32,
    rows: i32,
    hidden: u64,
    router: u64,
    gate: u64,
    up: u64,
    bypass: u64,
    middle: u64,
    gain: u64,
    weights: u64,
    perm: u64,
    ids: u64,
    offsets: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawQwenRoute>() == 112 && std::mem::offset_of!(RawQwenRoute, scores) == 104);

impl QwenRoute {
    pub const NAME: &'static str = "experts_qwen_route";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(512), whole(cards)), whole(2048)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(512), whole(cards)), whole(2048)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(512), whole(cards))])
    }

    /// So many bytes `gain` has; none if the numbers make no size.
    pub fn gain_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(8)), whole(1))])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 1..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.cards), 16)?;
        self.up.takes("up", Self::up_bytes(self.cards), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows, self.cards), 16)?;
        self.gain.takes("gain", Self::gain_bytes(self.rows), 4)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.cards))),
            (Use::In, "up", self.up.first(Self::up_bytes(self.cards))),
            (Use::In, "bypass", self.bypass.first(Self::bypass_bytes())),
            (Use::Out, "middle", self.middle.first(Self::middle_bytes(self.rows, self.cards))),
            (Use::Out, "gain", self.gain.first(Self::gain_bytes(self.rows))),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "perm", self.perm.first(Self::perm_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "offsets", self.offsets.first(Self::offsets_bytes(self.rows))),
            (Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenRoute> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenRoute {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            bypass: ground.address(self.bypass)?,
            middle: ground.address(self.middle)?,
            gain: ground.address(self.gain)?,
            weights: ground.address(self.weights)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            offsets: ground.address(self.offsets)?,
            scores: ground.address(self.scores)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_route)(&raw, queue) }, of.why)
    }
}

/// Add the local shared expert to routed outputs and post to the next mixer
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenSend {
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
pub(crate) struct RawQwenSend {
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
const _: () = assert!(size_of::<RawQwenSend>() == 96 && std::mem::offset_of!(RawQwenSend, down) == 88);

impl QwenSend {
    pub const NAME: &'static str = "experts_qwen_send";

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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenSend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenSend {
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

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_send)(&raw, queue) }, of.why)
    }
}

/// A round's experts on one of four cards in one launch: router, choice, plan, the chosen experts and the shared one; then the next mixer
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenMoe {
    /// 0..=3
    pub rank: i32,
    /// 1..=16
    pub rows: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [1010944], at a multiple of 16. links/qwen_letters.cuh
    pub post0: Spot,
    /// read and written: u8 [1010944], at a multiple of 16
    pub post1: Spot,
    /// read and written: u8 [1010944], at a multiple of 16
    pub post2: Spot,
    /// read and written: u8 [1010944], at a multiple of 16
    pub post3: Spot,
    /// read and written: half [rows][2048], at a multiple of 16. taken by the experts, then given by the mixer
    pub hidden: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub router: Spot,
    /// read: half [128][2048], at a multiple of 16. this card's quarter of the shared expert
    pub gate: Spot,
    /// read: half [128][2048], at a multiple of 16
    pub up: Spot,
    /// read: half [2048], at a multiple of 16
    pub bypass: Spot,
    /// read: half [2048][512], at a multiple of 16. whole; read are this card's 128 places
    pub down: Spot,
    /// read: u4 [256][2][128][2048], at a multiple of 8. as skinny has them
    pub w13: Spot,
    /// read: u8 [256][2][128][128], at a multiple of 16
    pub s13: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g13: Spot,
    /// read: u4 [256][2048][128], at a multiple of 8
    pub w2: Spot,
    /// read: u8 [256][2048][8], at a multiple of 16
    pub s2: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g2: Spot,
    /// read and written: f32 [16][3][32][4], at a multiple of 16. of a row for eight experts each: the four best, the other four, who they are; as all of these three zero before and after
    pub scores: Spot,
    /// read and written: half [129][16][16][8], at a multiple of 16. what gate and up let through, of the chosen experts in the order of their numbers, then of the shared one: eight places of all rows lie together
    pub middle: Spot,
    /// read and written: u32 [352], at a multiple of 16
    pub work: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16. from here on the mixer behind the experts, as state's qwen_mixer has it
    pub wide: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// written: half [rows][2048], at a multiple of 16; may be missing. if named, the mixer gives its rows here
    pub mixed: Option<Spot>,
    /// read: half [4][2048], at a multiple of 16; may be missing. these and mix_up all or none: without them the sums stay with the four cards for the launch behind, which takes them as this one's mixer would
    pub mix_norm: Option<Spot>,
    /// read: half [256][8192], at a multiple of 16; may be missing
    pub mix_down: Option<Spot>,
    /// read: half [8192][256], at a multiple of 16; may be missing
    pub mix_up: Option<Spot>,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
    /// read and written: f32 [147664], at a multiple of 16
    pub mix_work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenMoe {
    rank: i32,
    rows: i32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    hidden: u64,
    router: u64,
    gate: u64,
    up: u64,
    bypass: u64,
    down: u64,
    w13: u64,
    s13: u64,
    g13: u64,
    w2: u64,
    s2: u64,
    g2: u64,
    scores: u64,
    middle: u64,
    work: u64,
    wide: u64,
    gains: u64,
    mixed: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    mix_work: u64,
}
const _: () = assert!(size_of::<RawQwenMoe>() == 232 && std::mem::offset_of!(RawQwenMoe, mix_work) == 224);

impl QwenMoe {
    pub const NAME: &'static str = "experts_qwen_moe";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post0` has; none if the numbers make no size.
    pub fn post0_bytes() -> Option<u64> {
        bytes(8, &[whole(1010944)])
    }

    /// So many bytes `post1` has; none if the numbers make no size.
    pub fn post1_bytes() -> Option<u64> {
        bytes(8, &[whole(1010944)])
    }

    /// So many bytes `post2` has; none if the numbers make no size.
    pub fn post2_bytes() -> Option<u64> {
        bytes(8, &[whole(1010944)])
    }

    /// So many bytes `post3` has; none if the numbers make no size.
    pub fn post3_bytes() -> Option<u64> {
        bytes(8, &[whole(1010944)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(16, &[whole(128), whole(2048)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(128), whole(2048)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(512)])
    }

    /// So many bytes `w13` has; none if the numbers make no size.
    pub fn w13_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2), whole(128), whole(2048)])
    }

    /// So many bytes `s13` has; none if the numbers make no size.
    pub fn s13_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2), whole(128), whole(128)])
    }

    /// So many bytes `g13` has; none if the numbers make no size.
    pub fn g13_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2048), whole(128)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2048), whole(8)])
    }

    /// So many bytes `g2` has; none if the numbers make no size.
    pub fn g2_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(16), whole(3), whole(32), whole(4)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes() -> Option<u64> {
        bytes(16, &[whole(129), whole(16), whole(16), whole(8)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(352)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `mix_norm` has; none if the numbers make no size.
    pub fn mix_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `mix_down` has; none if the numbers make no size.
    pub fn mix_down_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(8192)])
    }

    /// So many bytes `mix_up` has; none if the numbers make no size.
    pub fn mix_up_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(256)])
    }

    /// So many bytes `mix_block` has; none if the numbers make no size.
    pub fn mix_block_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8192)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(32, &[whole(147664)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.w13.takes("w13", Self::w13_bytes(), 8)?;
        self.s13.takes("s13", Self::s13_bytes(), 16)?;
        self.g13.takes("g13", Self::g13_bytes(), 4)?;
        self.w2.takes("w2", Self::w2_bytes(), 8)?;
        self.s2.takes("s2", Self::s2_bytes(), 16)?;
        self.g2.takes("g2", Self::g2_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.middle.takes("middle", Self::middle_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.mix_norm.map_or(Ok(()), |spot| spot.takes("mix_norm", Self::mix_norm_bytes(), 16))?;
        self.mix_down.map_or(Ok(()), |spot| spot.takes("mix_down", Self::mix_down_bytes(), 16))?;
        self.mix_up.map_or(Ok(()), |spot| spot.takes("mix_up", Self::mix_up_bytes(), 16))?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.mix_work.takes("mix_work", Self::mix_work_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "post0", self.post0.first(Self::post0_bytes()))),
            Some((Use::InOut, "post1", self.post1.first(Self::post1_bytes()))),
            Some((Use::InOut, "post2", self.post2.first(Self::post2_bytes()))),
            Some((Use::InOut, "post3", self.post3.first(Self::post3_bytes()))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "router", self.router.first(Self::router_bytes()))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            Some((Use::In, "bypass", self.bypass.first(Self::bypass_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "w13", self.w13.first(Self::w13_bytes()))),
            Some((Use::In, "s13", self.s13.first(Self::s13_bytes()))),
            Some((Use::In, "g13", self.g13.first(Self::g13_bytes()))),
            Some((Use::In, "w2", self.w2.first(Self::w2_bytes()))),
            Some((Use::In, "s2", self.s2.first(Self::s2_bytes()))),
            Some((Use::In, "g2", self.g2.first(Self::g2_bytes()))),
            Some((Use::InOut, "scores", self.scores.first(Self::scores_bytes()))),
            Some((Use::InOut, "middle", self.middle.first(Self::middle_bytes()))),
            Some((Use::InOut, "work", self.work.first(Self::work_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            self.mix_norm.map(|spot| (Use::In, "mix_norm", spot.first(Self::mix_norm_bytes()))),
            self.mix_down.map(|spot| (Use::In, "mix_down", spot.first(Self::mix_down_bytes()))),
            self.mix_up.map(|spot| (Use::In, "mix_up", spot.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            Some((Use::InOut, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenMoe> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenMoe {
            rank: self.rank,
            rows: self.rows,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            bypass: ground.address(self.bypass)?,
            down: ground.address(self.down)?,
            w13: ground.address(self.w13)?,
            s13: ground.address(self.s13)?,
            g13: ground.address(self.g13)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            g2: ground.address(self.g2)?,
            scores: ground.address(self.scores)?,
            middle: ground.address(self.middle)?,
            work: ground.address(self.work)?,
            wide: ground.address(self.wide)?,
            gains: ground.address(self.gains)?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_norm: self.mix_norm.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_down: self.mix_down.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_up: self.mix_up.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_work: ground.address(self.mix_work)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_moe)(&raw, queue) }, of.why)
    }
}

/// A round's whole experts on one card in one launch: router, choice, plan, the chosen experts and the shared one; then the next mixer
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenMoeOne {
    /// 1..=16
    pub rows: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub router: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub gate: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub up: Spot,
    /// read: half [2048], at a multiple of 16
    pub bypass: Spot,
    /// read: half [2048][512], at a multiple of 16
    pub down: Spot,
    /// read: u4 [256][2][512][2048], at a multiple of 8
    pub w13: Spot,
    /// read: u8 [256][2][512][128], at a multiple of 16
    pub s13: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g13: Spot,
    /// read: u4 [256][2048][512], at a multiple of 8
    pub w2: Spot,
    /// read: u8 [256][2048][32], at a multiple of 16
    pub s2: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g2: Spot,
    /// read and written: f32 [16][3][32][4], at a multiple of 16
    pub scores: Spot,
    /// read and written: half [129][16][64][8], at a multiple of 16
    pub middle: Spot,
    /// read and written: u32 [352], at a multiple of 16
    pub work: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub mixed: Option<Spot>,
    /// read: half [4][2048], at a multiple of 16; may be missing
    pub mix_norm: Option<Spot>,
    /// read: half [256][8192], at a multiple of 16; may be missing
    pub mix_down: Option<Spot>,
    /// read: half [8192][256], at a multiple of 16; may be missing
    pub mix_up: Option<Spot>,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
    /// read and written: f32 [590032], at a multiple of 16
    pub mix_work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenMoeOne {
    rows: i32,
    state: u64,
    post: u64,
    hidden: u64,
    router: u64,
    gate: u64,
    up: u64,
    bypass: u64,
    down: u64,
    w13: u64,
    s13: u64,
    g13: u64,
    w2: u64,
    s2: u64,
    g2: u64,
    scores: u64,
    middle: u64,
    work: u64,
    wide: u64,
    gains: u64,
    mixed: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    mix_work: u64,
}
const _: () = assert!(size_of::<RawQwenMoeOne>() == 208 && std::mem::offset_of!(RawQwenMoeOne, mix_work) == 200);

impl QwenMoeOne {
    pub const NAME: &'static str = "experts_qwen_moe_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(419584)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(2048)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(2048)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(512)])
    }

    /// So many bytes `w13` has; none if the numbers make no size.
    pub fn w13_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2), whole(512), whole(2048)])
    }

    /// So many bytes `s13` has; none if the numbers make no size.
    pub fn s13_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2), whole(512), whole(128)])
    }

    /// So many bytes `g13` has; none if the numbers make no size.
    pub fn g13_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2048), whole(512)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2048), whole(32)])
    }

    /// So many bytes `g2` has; none if the numbers make no size.
    pub fn g2_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(16), whole(3), whole(32), whole(4)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes() -> Option<u64> {
        bytes(16, &[whole(129), whole(16), whole(64), whole(8)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(352)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `mix_norm` has; none if the numbers make no size.
    pub fn mix_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `mix_down` has; none if the numbers make no size.
    pub fn mix_down_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(8192)])
    }

    /// So many bytes `mix_up` has; none if the numbers make no size.
    pub fn mix_up_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(256)])
    }

    /// So many bytes `mix_block` has; none if the numbers make no size.
    pub fn mix_block_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8192)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(32, &[whole(590032)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.w13.takes("w13", Self::w13_bytes(), 8)?;
        self.s13.takes("s13", Self::s13_bytes(), 16)?;
        self.g13.takes("g13", Self::g13_bytes(), 4)?;
        self.w2.takes("w2", Self::w2_bytes(), 8)?;
        self.s2.takes("s2", Self::s2_bytes(), 16)?;
        self.g2.takes("g2", Self::g2_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.middle.takes("middle", Self::middle_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.mix_norm.map_or(Ok(()), |spot| spot.takes("mix_norm", Self::mix_norm_bytes(), 16))?;
        self.mix_down.map_or(Ok(()), |spot| spot.takes("mix_down", Self::mix_down_bytes(), 16))?;
        self.mix_up.map_or(Ok(()), |spot| spot.takes("mix_up", Self::mix_up_bytes(), 16))?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.mix_work.takes("mix_work", Self::mix_work_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "post", self.post.first(Self::post_bytes()))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "router", self.router.first(Self::router_bytes()))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            Some((Use::In, "bypass", self.bypass.first(Self::bypass_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "w13", self.w13.first(Self::w13_bytes()))),
            Some((Use::In, "s13", self.s13.first(Self::s13_bytes()))),
            Some((Use::In, "g13", self.g13.first(Self::g13_bytes()))),
            Some((Use::In, "w2", self.w2.first(Self::w2_bytes()))),
            Some((Use::In, "s2", self.s2.first(Self::s2_bytes()))),
            Some((Use::In, "g2", self.g2.first(Self::g2_bytes()))),
            Some((Use::InOut, "scores", self.scores.first(Self::scores_bytes()))),
            Some((Use::InOut, "middle", self.middle.first(Self::middle_bytes()))),
            Some((Use::InOut, "work", self.work.first(Self::work_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            self.mix_norm.map(|spot| (Use::In, "mix_norm", spot.first(Self::mix_norm_bytes()))),
            self.mix_down.map(|spot| (Use::In, "mix_down", spot.first(Self::mix_down_bytes()))),
            self.mix_up.map(|spot| (Use::In, "mix_up", spot.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            Some((Use::InOut, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenMoeOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenMoeOne {
            rows: self.rows,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            bypass: ground.address(self.bypass)?,
            down: ground.address(self.down)?,
            w13: ground.address(self.w13)?,
            s13: ground.address(self.s13)?,
            g13: ground.address(self.g13)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            g2: ground.address(self.g2)?,
            scores: ground.address(self.scores)?,
            middle: ground.address(self.middle)?,
            work: ground.address(self.work)?,
            wide: ground.address(self.wide)?,
            gains: ground.address(self.gains)?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_norm: self.mix_norm.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_down: self.mix_down.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_up: self.mix_up.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_work: ground.address(self.mix_work)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_moe_one)(&raw, queue) }, of.why)
    }
}

/// A round's whole experts on one card with twelve-bit shared expert and mixer weights
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenMoeTwelveOne {
    /// 1..=16
    pub rows: i32,
    /// 2^(by - 3) for gate, up, down, mix_down, mix_up
    pub scale: [f32; 5],
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub router: Spot,
    /// read: u8 [1572864], at a multiple of 16. 512 x 2048 in twelve-bit shared_up units
    pub gate: Spot,
    /// read: u8 [1572864], at a multiple of 16. 512 x 2048 in twelve-bit shared_up units
    pub up: Spot,
    /// read: half [2048], at a multiple of 16
    pub bypass: Spot,
    /// read: u8 [1572864], at a multiple of 16. 2048 x 512 in twelve-bit shared_down units
    pub down: Spot,
    /// read: u4 [256][2][512][2048], at a multiple of 8
    pub w13: Spot,
    /// read: u8 [256][2][512][128], at a multiple of 16
    pub s13: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g13: Spot,
    /// read: u4 [256][2048][512], at a multiple of 8
    pub w2: Spot,
    /// read: u8 [256][2048][32], at a multiple of 16
    pub s2: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g2: Spot,
    /// read and written: f32 [16][3][32][4], at a multiple of 16
    pub scores: Spot,
    /// read and written: half [129][16][64][8], at a multiple of 16
    pub middle: Spot,
    /// read and written: u32 [352], at a multiple of 16
    pub work: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub mixed: Option<Spot>,
    /// read: half [4][2048], at a multiple of 16; may be missing
    pub mix_norm: Option<Spot>,
    /// read: u8 [3145728], at a multiple of 16; may be missing. 256 x 8192 in twelve-bit units
    pub mix_down: Option<Spot>,
    /// read: u8 [3145728], at a multiple of 16; may be missing. 8192 x 256 in twelve-bit units
    pub mix_up: Option<Spot>,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
    /// read and written: f32 [590032], at a multiple of 16
    pub mix_work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenMoeTwelveOne {
    rows: i32,
    scale: [f32; 5],
    state: u64,
    post: u64,
    hidden: u64,
    router: u64,
    gate: u64,
    up: u64,
    bypass: u64,
    down: u64,
    w13: u64,
    s13: u64,
    g13: u64,
    w2: u64,
    s2: u64,
    g2: u64,
    scores: u64,
    middle: u64,
    work: u64,
    wide: u64,
    gains: u64,
    mixed: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    mix_work: u64,
}
const _: () = assert!(size_of::<RawQwenMoeTwelveOne>() == 224 && std::mem::offset_of!(RawQwenMoeTwelveOne, mix_work) == 216);

impl QwenMoeTwelveOne {
    pub const NAME: &'static str = "experts_qwen_moe_twelve_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(419584)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(8, &[whole(1572864)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(1572864)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(1572864)])
    }

    /// So many bytes `w13` has; none if the numbers make no size.
    pub fn w13_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2), whole(512), whole(2048)])
    }

    /// So many bytes `s13` has; none if the numbers make no size.
    pub fn s13_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2), whole(512), whole(128)])
    }

    /// So many bytes `g13` has; none if the numbers make no size.
    pub fn g13_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2048), whole(512)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2048), whole(32)])
    }

    /// So many bytes `g2` has; none if the numbers make no size.
    pub fn g2_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(16), whole(3), whole(32), whole(4)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes() -> Option<u64> {
        bytes(16, &[whole(129), whole(16), whole(64), whole(8)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(352)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `mix_norm` has; none if the numbers make no size.
    pub fn mix_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `mix_down` has; none if the numbers make no size.
    pub fn mix_down_bytes() -> Option<u64> {
        bytes(8, &[whole(3145728)])
    }

    /// So many bytes `mix_up` has; none if the numbers make no size.
    pub fn mix_up_bytes() -> Option<u64> {
        bytes(8, &[whole(3145728)])
    }

    /// So many bytes `mix_block` has; none if the numbers make no size.
    pub fn mix_block_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8192)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(32, &[whole(590032)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.w13.takes("w13", Self::w13_bytes(), 8)?;
        self.s13.takes("s13", Self::s13_bytes(), 16)?;
        self.g13.takes("g13", Self::g13_bytes(), 4)?;
        self.w2.takes("w2", Self::w2_bytes(), 8)?;
        self.s2.takes("s2", Self::s2_bytes(), 16)?;
        self.g2.takes("g2", Self::g2_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.middle.takes("middle", Self::middle_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.mix_norm.map_or(Ok(()), |spot| spot.takes("mix_norm", Self::mix_norm_bytes(), 16))?;
        self.mix_down.map_or(Ok(()), |spot| spot.takes("mix_down", Self::mix_down_bytes(), 16))?;
        self.mix_up.map_or(Ok(()), |spot| spot.takes("mix_up", Self::mix_up_bytes(), 16))?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.mix_work.takes("mix_work", Self::mix_work_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "post", self.post.first(Self::post_bytes()))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "router", self.router.first(Self::router_bytes()))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            Some((Use::In, "bypass", self.bypass.first(Self::bypass_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "w13", self.w13.first(Self::w13_bytes()))),
            Some((Use::In, "s13", self.s13.first(Self::s13_bytes()))),
            Some((Use::In, "g13", self.g13.first(Self::g13_bytes()))),
            Some((Use::In, "w2", self.w2.first(Self::w2_bytes()))),
            Some((Use::In, "s2", self.s2.first(Self::s2_bytes()))),
            Some((Use::In, "g2", self.g2.first(Self::g2_bytes()))),
            Some((Use::InOut, "scores", self.scores.first(Self::scores_bytes()))),
            Some((Use::InOut, "middle", self.middle.first(Self::middle_bytes()))),
            Some((Use::InOut, "work", self.work.first(Self::work_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            self.mix_norm.map(|spot| (Use::In, "mix_norm", spot.first(Self::mix_norm_bytes()))),
            self.mix_down.map(|spot| (Use::In, "mix_down", spot.first(Self::mix_down_bytes()))),
            self.mix_up.map(|spot| (Use::In, "mix_up", spot.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            Some((Use::InOut, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenMoeTwelveOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenMoeTwelveOne {
            rows: self.rows,
            scale: self.scale,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            bypass: ground.address(self.bypass)?,
            down: ground.address(self.down)?,
            w13: ground.address(self.w13)?,
            s13: ground.address(self.s13)?,
            g13: ground.address(self.g13)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            g2: ground.address(self.g2)?,
            scores: ground.address(self.scores)?,
            middle: ground.address(self.middle)?,
            work: ground.address(self.work)?,
            wide: ground.address(self.wide)?,
            gains: ground.address(self.gains)?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_norm: self.mix_norm.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_down: self.mix_down.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_up: self.mix_up.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_work: ground.address(self.mix_work)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_moe_twelve_one)(&raw, queue) }, of.why)
    }
}

/// A round's whole experts on one card for 1 to 64 rows, reading each chosen expert's weights once, with the next mixer
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenWideOne {
    /// 1..=64
    pub rows: i32,
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub router: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub gate: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub up: Spot,
    /// read: half [2048], at a multiple of 16
    pub bypass: Spot,
    /// read: half [2048][512], at a multiple of 16
    pub down: Spot,
    /// read: u4 [256][2][512][2048], at a multiple of 8
    pub w13: Spot,
    /// read: u8 [256][2][512][128], at a multiple of 16
    pub s13: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g13: Spot,
    /// read: u4 [256][2048][512], at a multiple of 8
    pub w2: Spot,
    /// read: u8 [256][2048][32], at a multiple of 16
    pub s2: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g2: Spot,
    /// work space: u8 [5015552], at a multiple of 256
    pub work: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub mixed: Option<Spot>,
    /// read: half [4][2048], at a multiple of 16; may be missing
    pub mix_norm: Option<Spot>,
    /// read: half [256][8192], at a multiple of 16; may be missing
    pub mix_down: Option<Spot>,
    /// read: half [8192][256], at a multiple of 16; may be missing
    pub mix_up: Option<Spot>,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawQwenWideOne {
    rows: i32,
    hidden: u64,
    router: u64,
    gate: u64,
    up: u64,
    bypass: u64,
    down: u64,
    w13: u64,
    s13: u64,
    g13: u64,
    w2: u64,
    s2: u64,
    g2: u64,
    work: u64,
    wide: u64,
    gains: u64,
    mixed: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
}
const _: () = assert!(size_of::<RawQwenWideOne>() == 168 && std::mem::offset_of!(RawQwenWideOne, mix_block) == 160);

impl QwenWideOne {
    pub const NAME: &'static str = "experts_qwen_wide_one";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(2048)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(2048)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(512)])
    }

    /// So many bytes `w13` has; none if the numbers make no size.
    pub fn w13_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2), whole(512), whole(2048)])
    }

    /// So many bytes `s13` has; none if the numbers make no size.
    pub fn s13_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2), whole(512), whole(128)])
    }

    /// So many bytes `g13` has; none if the numbers make no size.
    pub fn g13_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2048), whole(512)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2048), whole(32)])
    }

    /// So many bytes `g2` has; none if the numbers make no size.
    pub fn g2_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(5015552)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `mix_norm` has; none if the numbers make no size.
    pub fn mix_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `mix_down` has; none if the numbers make no size.
    pub fn mix_down_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(8192)])
    }

    /// So many bytes `mix_up` has; none if the numbers make no size.
    pub fn mix_up_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(256)])
    }

    /// So many bytes `mix_block` has; none if the numbers make no size.
    pub fn mix_block_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8192)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.w13.takes("w13", Self::w13_bytes(), 8)?;
        self.s13.takes("s13", Self::s13_bytes(), 16)?;
        self.g13.takes("g13", Self::g13_bytes(), 4)?;
        self.w2.takes("w2", Self::w2_bytes(), 8)?;
        self.s2.takes("s2", Self::s2_bytes(), 16)?;
        self.g2.takes("g2", Self::g2_bytes(), 4)?;
        self.work.takes("work", Self::work_bytes(), 256)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.mix_norm.map_or(Ok(()), |spot| spot.takes("mix_norm", Self::mix_norm_bytes(), 16))?;
        self.mix_down.map_or(Ok(()), |spot| spot.takes("mix_down", Self::mix_down_bytes(), 16))?;
        self.mix_up.map_or(Ok(()), |spot| spot.takes("mix_up", Self::mix_up_bytes(), 16))?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "router", self.router.first(Self::router_bytes()))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            Some((Use::In, "bypass", self.bypass.first(Self::bypass_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "w13", self.w13.first(Self::w13_bytes()))),
            Some((Use::In, "s13", self.s13.first(Self::s13_bytes()))),
            Some((Use::In, "g13", self.g13.first(Self::g13_bytes()))),
            Some((Use::In, "w2", self.w2.first(Self::w2_bytes()))),
            Some((Use::In, "s2", self.s2.first(Self::s2_bytes()))),
            Some((Use::In, "g2", self.g2.first(Self::g2_bytes()))),
            Some((Use::Work, "work", self.work.first(Self::work_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            self.mix_norm.map(|spot| (Use::In, "mix_norm", spot.first(Self::mix_norm_bytes()))),
            self.mix_down.map(|spot| (Use::In, "mix_down", spot.first(Self::mix_down_bytes()))),
            self.mix_up.map(|spot| (Use::In, "mix_up", spot.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenWideOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenWideOne {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            bypass: ground.address(self.bypass)?,
            down: ground.address(self.down)?,
            w13: ground.address(self.w13)?,
            s13: ground.address(self.s13)?,
            g13: ground.address(self.g13)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            g2: ground.address(self.g2)?,
            work: ground.address(self.work)?,
            wide: ground.address(self.wide)?,
            gains: ground.address(self.gains)?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_norm: self.mix_norm.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_down: self.mix_down.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_up: self.mix_up.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_wide_one)(&raw, queue) }, of.why)
    }
}

/// A round's whole experts on one card for 1 to 64 rows with twelve-bit shared expert and mixer weights
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenWideTwelveOne {
    /// 1..=64
    pub rows: i32,
    /// 2^(by - 3) for gate, up, down, mix_down, mix_up
    pub scale: [f32; 5],
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub router: Spot,
    /// read: u8 [1572864], at a multiple of 16. 512 x 2048 in twelve-bit shared_up units
    pub gate: Spot,
    /// read: u8 [1572864], at a multiple of 16. 512 x 2048 in twelve-bit shared_up units
    pub up: Spot,
    /// read: half [2048], at a multiple of 16
    pub bypass: Spot,
    /// read: u8 [1572864], at a multiple of 16. 2048 x 512 in twelve-bit shared_down units
    pub down: Spot,
    /// read: u4 [256][2][512][2048], at a multiple of 8
    pub w13: Spot,
    /// read: u8 [256][2][512][128], at a multiple of 16
    pub s13: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g13: Spot,
    /// read: u4 [256][2048][512], at a multiple of 8
    pub w2: Spot,
    /// read: u8 [256][2048][32], at a multiple of 16
    pub s2: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g2: Spot,
    /// work space: u8 [5015552], at a multiple of 256
    pub work: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub mixed: Option<Spot>,
    /// read: half [4][2048], at a multiple of 16; may be missing
    pub mix_norm: Option<Spot>,
    /// read: u8 [3145728], at a multiple of 16; may be missing. 256 x 8192 in twelve-bit units
    pub mix_down: Option<Spot>,
    /// read: u8 [3145728], at a multiple of 16; may be missing. 8192 x 256 in twelve-bit units
    pub mix_up: Option<Spot>,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawQwenWideTwelveOne {
    rows: i32,
    scale: [f32; 5],
    hidden: u64,
    router: u64,
    gate: u64,
    up: u64,
    bypass: u64,
    down: u64,
    w13: u64,
    s13: u64,
    g13: u64,
    w2: u64,
    s2: u64,
    g2: u64,
    work: u64,
    wide: u64,
    gains: u64,
    mixed: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
}
const _: () = assert!(size_of::<RawQwenWideTwelveOne>() == 184 && std::mem::offset_of!(RawQwenWideTwelveOne, mix_block) == 176);

impl QwenWideTwelveOne {
    pub const NAME: &'static str = "experts_qwen_wide_twelve_one";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(8, &[whole(1572864)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(1572864)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(1572864)])
    }

    /// So many bytes `w13` has; none if the numbers make no size.
    pub fn w13_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2), whole(512), whole(2048)])
    }

    /// So many bytes `s13` has; none if the numbers make no size.
    pub fn s13_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2), whole(512), whole(128)])
    }

    /// So many bytes `g13` has; none if the numbers make no size.
    pub fn g13_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2048), whole(512)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2048), whole(32)])
    }

    /// So many bytes `g2` has; none if the numbers make no size.
    pub fn g2_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(5015552)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `mix_norm` has; none if the numbers make no size.
    pub fn mix_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `mix_down` has; none if the numbers make no size.
    pub fn mix_down_bytes() -> Option<u64> {
        bytes(8, &[whole(3145728)])
    }

    /// So many bytes `mix_up` has; none if the numbers make no size.
    pub fn mix_up_bytes() -> Option<u64> {
        bytes(8, &[whole(3145728)])
    }

    /// So many bytes `mix_block` has; none if the numbers make no size.
    pub fn mix_block_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8192)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.w13.takes("w13", Self::w13_bytes(), 8)?;
        self.s13.takes("s13", Self::s13_bytes(), 16)?;
        self.g13.takes("g13", Self::g13_bytes(), 4)?;
        self.w2.takes("w2", Self::w2_bytes(), 8)?;
        self.s2.takes("s2", Self::s2_bytes(), 16)?;
        self.g2.takes("g2", Self::g2_bytes(), 4)?;
        self.work.takes("work", Self::work_bytes(), 256)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.mix_norm.map_or(Ok(()), |spot| spot.takes("mix_norm", Self::mix_norm_bytes(), 16))?;
        self.mix_down.map_or(Ok(()), |spot| spot.takes("mix_down", Self::mix_down_bytes(), 16))?;
        self.mix_up.map_or(Ok(()), |spot| spot.takes("mix_up", Self::mix_up_bytes(), 16))?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "router", self.router.first(Self::router_bytes()))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            Some((Use::In, "bypass", self.bypass.first(Self::bypass_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "w13", self.w13.first(Self::w13_bytes()))),
            Some((Use::In, "s13", self.s13.first(Self::s13_bytes()))),
            Some((Use::In, "g13", self.g13.first(Self::g13_bytes()))),
            Some((Use::In, "w2", self.w2.first(Self::w2_bytes()))),
            Some((Use::In, "s2", self.s2.first(Self::s2_bytes()))),
            Some((Use::In, "g2", self.g2.first(Self::g2_bytes()))),
            Some((Use::Work, "work", self.work.first(Self::work_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            self.mix_norm.map(|spot| (Use::In, "mix_norm", spot.first(Self::mix_norm_bytes()))),
            self.mix_down.map(|spot| (Use::In, "mix_down", spot.first(Self::mix_down_bytes()))),
            self.mix_up.map(|spot| (Use::In, "mix_up", spot.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenWideTwelveOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenWideTwelveOne {
            rows: self.rows,
            scale: self.scale,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            bypass: ground.address(self.bypass)?,
            down: ground.address(self.down)?,
            w13: ground.address(self.w13)?,
            s13: ground.address(self.s13)?,
            g13: ground.address(self.g13)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            g2: ground.address(self.g2)?,
            work: ground.address(self.work)?,
            wide: ground.address(self.wide)?,
            gains: ground.address(self.gains)?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_norm: self.mix_norm.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_down: self.mix_down.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_up: self.mix_up.map_or(Ok(0), |spot| ground.address(spot))?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_wide_twelve_one)(&raw, queue) }, of.why)
    }
}

/// Place up to 16 rows of FP16 expert sums into a one-card PostT<1> page for state_qwen_lexed_one
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPostOne {
    /// 1..=16
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub sums: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPostOne {
    rows: i32,
    sums: u64,
    post: u64,
}
const _: () = assert!(size_of::<RawQwenPostOne>() == 24 && std::mem::offset_of!(RawQwenPostOne, post) == 16);

impl QwenPostOne {
    pub const NAME: &'static str = "experts_qwen_post_one";

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(419584)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::InOut, "post", self.post.first(Self::post_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPostOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPostOne {
            rows: self.rows,
            sums: ground.address(self.sums)?,
            post: ground.address(self.post)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_post_one)(&raw, queue) }, of.why)
    }
}

/// Full FP32 gate projection on this rank's quarter of a prompt
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashLogits {
    /// 7..=4092
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [384][5120][2], at a multiple of 16
    pub router: Spot,
    /// written: f32 [up(rows, 4) / 4][384], at a multiple of 16
    pub logits: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashLogits {
    rows: i32,
    rank: i32,
    hidden: u64,
    router: u64,
    logits: u64,
}
const _: () = assert!(size_of::<RawFlashLogits>() == 32 && std::mem::offset_of!(RawFlashLogits, logits) == 24);

impl FlashLogits {
    pub const NAME: &'static str = "experts_flash_logits";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(2)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(rows), whole(4)), whole(4)), whole(384)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("rank", &[self.rank], 0..=3)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::Out, "logits", self.logits.first(Self::logits_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashLogits> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashLogits {
            rows: self.rows,
            rank: self.rank,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            logits: ground.address(self.logits)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_logits)(&raw, queue) }, of.why)
    }
}

/// Biased top six with unbiased gains, posted to all four ranks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashChoose {
    /// 7..=4092
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read: f32 [up(rows, 4) / 4][384], at a multiple of 16
    pub logits: Spot,
    /// read: f32 [384], at a multiple of 16
    pub bias: Spot,
    /// read and written: u8 [rows][48], at a multiple of 16
    pub dst0: Spot,
    /// read and written: u8 [rows][48], at a multiple of 16
    pub dst1: Spot,
    /// read and written: u8 [rows][48], at a multiple of 16
    pub dst2: Spot,
    /// read and written: u8 [rows][48], at a multiple of 16
    pub dst3: Spot,
    /// read: u8 [rows], at a multiple of 1; may be missing. as in rank_slots
    pub kinds: Option<Spot>,
    /// read: f32 [384], at a multiple of 16; may be missing
    pub picture_bias: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawFlashChoose {
    rows: i32,
    rank: i32,
    logits: u64,
    bias: u64,
    dst0: u64,
    dst1: u64,
    dst2: u64,
    dst3: u64,
    kinds: u64,
    picture_bias: u64,
}
const _: () = assert!(size_of::<RawFlashChoose>() == 72 && std::mem::offset_of!(RawFlashChoose, picture_bias) == 64);

impl FlashChoose {
    pub const NAME: &'static str = "experts_flash_choose";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(rows), whole(4)), whole(4)), whole(384)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `dst0` has; none if the numbers make no size.
    pub fn dst0_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(48)])
    }

    /// So many bytes `dst1` has; none if the numbers make no size.
    pub fn dst1_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(48)])
    }

    /// So many bytes `dst2` has; none if the numbers make no size.
    pub fn dst2_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(48)])
    }

    /// So many bytes `dst3` has; none if the numbers make no size.
    pub fn dst3_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(48)])
    }

    /// So many bytes `kinds` has; none if the numbers make no size.
    pub fn kinds_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `picture_bias` has; none if the numbers make no size.
    pub fn picture_bias_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("rank", &[self.rank], 0..=3)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.dst0.takes("dst0", Self::dst0_bytes(self.rows), 16)?;
        self.dst1.takes("dst1", Self::dst1_bytes(self.rows), 16)?;
        self.dst2.takes("dst2", Self::dst2_bytes(self.rows), 16)?;
        self.dst3.takes("dst3", Self::dst3_bytes(self.rows), 16)?;
        self.kinds.map_or(Ok(()), |spot| spot.takes("kinds", Self::kinds_bytes(self.rows), 1))?;
        self.picture_bias.map_or(Ok(()), |spot| spot.takes("picture_bias", Self::picture_bias_bytes(), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "logits", self.logits.first(Self::logits_bytes(self.rows)))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes()))),
            Some((Use::InOut, "dst0", self.dst0.first(Self::dst0_bytes(self.rows)))),
            Some((Use::InOut, "dst1", self.dst1.first(Self::dst1_bytes(self.rows)))),
            Some((Use::InOut, "dst2", self.dst2.first(Self::dst2_bytes(self.rows)))),
            Some((Use::InOut, "dst3", self.dst3.first(Self::dst3_bytes(self.rows)))),
            self.kinds.map(|spot| (Use::In, "kinds", spot.first(Self::kinds_bytes(self.rows)))),
            self.picture_bias.map(|spot| (Use::In, "picture_bias", spot.first(Self::picture_bias_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashChoose> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashChoose {
            rows: self.rows,
            rank: self.rank,
            logits: ground.address(self.logits)?,
            bias: ground.address(self.bias)?,
            dst0: ground.address(self.dst0)?,
            dst1: ground.address(self.dst1)?,
            dst2: ground.address(self.dst2)?,
            dst3: ground.address(self.dst3)?,
            kinds: self.kinds.map_or(Ok(0), |spot| ground.address(spot))?,
            picture_bias: self.picture_bias.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_choose)(&raw, queue) }, of.why)
    }
}

/// Choose experts by row stripe, share winners, then group slots in order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongRoute {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1024..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub router: Spot,
    /// read: half [512 / cards][2048], at a multiple of 16
    pub gate: Spot,
    /// read: half [512 / cards][2048], at a multiple of 16
    pub up: Spot,
    /// read: half [2048], at a multiple of 16
    pub bypass: Spot,
    /// written: half [rows][512 / cards], at a multiple of 16
    pub middle: Spot,
    /// written: f32 [rows], at a multiple of 4
    pub gain: Spot,
    /// written: f32 [rows][8], at a multiple of 4
    pub weights: Spot,
    /// written: i32 [rows * 8], at a multiple of 4
    pub perm: Spot,
    /// written: i32 [rows * 8], at a multiple of 4
    pub ids: Spot,
    /// written: i32 [(rows * 8) + 1], at a multiple of 4
    pub offsets: Spot,
    /// work space: f32 [rows][256], at a multiple of 16
    pub scores: Spot,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [768], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [768], at a multiple of 16; may be missing
    pub mail2: Option<Spot>,
    /// read and written: u8 [768], at a multiple of 16; may be missing
    pub mail3: Option<Spot>,
    /// written: f32 [rows][16], at a multiple of 16
    pub peer0: Spot,
    /// written: f32 [rows][16], at a multiple of 16; may be missing
    pub peer1: Option<Spot>,
    /// written: f32 [rows][16], at a multiple of 16; may be missing
    pub peer2: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawQwenLongRoute {
    rank: i32,
    cards: i32,
    rows: i32,
    hidden: u64,
    router: u64,
    gate: u64,
    up: u64,
    bypass: u64,
    middle: u64,
    gain: u64,
    weights: u64,
    perm: u64,
    ids: u64,
    offsets: u64,
    scores: u64,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
}
const _: () = assert!(size_of::<RawQwenLongRoute>() == 176 && std::mem::offset_of!(RawQwenLongRoute, peer2) == 168);

impl QwenLongRoute {
    pub const NAME: &'static str = "experts_qwen_long_route";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(512), whole(cards)), whole(2048)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(512), whole(cards)), whole(2048)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(512), whole(cards))])
    }

    /// So many bytes `gain` has; none if the numbers make no size.
    pub fn gain_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(8)), whole(1))])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(256)])
    }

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

    /// So many bytes `peer0` has; none if the numbers make no size.
    pub fn peer0_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16)])
    }

    /// So many bytes `peer1` has; none if the numbers make no size.
    pub fn peer1_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16)])
    }

    /// So many bytes `peer2` has; none if the numbers make no size.
    pub fn peer2_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 1024..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.cards), 16)?;
        self.up.takes("up", Self::up_bytes(self.cards), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows, self.cards), 16)?;
        self.gain.takes("gain", Self::gain_bytes(self.rows), 4)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 16)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(), 16))?;
        self.peer0.takes("peer0", Self::peer0_bytes(self.rows), 16)?;
        self.peer1.map_or(Ok(()), |spot| spot.takes("peer1", Self::peer1_bytes(self.rows), 16))?;
        self.peer2.map_or(Ok(()), |spot| spot.takes("peer2", Self::peer2_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "router", self.router.first(Self::router_bytes()))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes(self.cards)))),
            Some((Use::In, "up", self.up.first(Self::up_bytes(self.cards)))),
            Some((Use::In, "bypass", self.bypass.first(Self::bypass_bytes()))),
            Some((Use::Out, "middle", self.middle.first(Self::middle_bytes(self.rows, self.cards)))),
            Some((Use::Out, "gain", self.gain.first(Self::gain_bytes(self.rows)))),
            Some((Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows)))),
            Some((Use::Out, "perm", self.perm.first(Self::perm_bytes(self.rows)))),
            Some((Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::Out, "offsets", self.offsets.first(Self::offsets_bytes(self.rows)))),
            Some((Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows)))),
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes()))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes()))),
            Some((Use::Out, "peer0", self.peer0.first(Self::peer0_bytes(self.rows)))),
            self.peer1.map(|spot| (Use::Out, "peer1", spot.first(Self::peer1_bytes(self.rows)))),
            self.peer2.map(|spot| (Use::Out, "peer2", spot.first(Self::peer2_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongRoute> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongRoute {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            bypass: ground.address(self.bypass)?,
            middle: ground.address(self.middle)?,
            gain: ground.address(self.gain)?,
            weights: ground.address(self.weights)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            offsets: ground.address(self.offsets)?,
            scores: ground.address(self.scores)?,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            peer0: ground.address(self.peer0)?,
            peer1: self.peer1.map_or(Ok(0), |spot| ground.address(spot))?,
            peer2: self.peer2.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_route)(&raw, queue) }, of.why)
    }
}

/// The eight routed experts of every row of a prompt on one of four cards: what each of them adds to the row, as halves
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenRows {
    /// 64..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: f32 [rows][8], at a multiple of 4
    pub weights: Spot,
    /// read: i32 [rows * 8], at a multiple of 4
    pub perm: Spot,
    /// read: i32 [rows * 8], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [(rows * 8) + 1], at a multiple of 4
    pub offsets: Spot,
    /// read: u4 [256][2][128][2048], at a multiple of 16. gate then up inside each expert
    pub w13: Spot,
    /// read: u8 [256][2][128][128], at a multiple of 16
    pub s13: Spot,
    /// read: f32 [256], at a multiple of 4. one common gate/up global per expert
    pub g13: Spot,
    /// read: u4 [256][2048][128], at a multiple of 16
    pub w2: Spot,
    /// read: u8 [256][2048][8], at a multiple of 16
    pub s2: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g2: Spot,
    /// work space: half [rows][8][128], at a multiple of 16. SiLU(gate*x) * (up*x), no clamp
    pub middle: Spot,
    /// written: half [rows][8][2048], at a multiple of 16. links qwen_share_experts adds them
    pub parts: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenRows {
    rows: i32,
    hidden: u64,
    weights: u64,
    perm: u64,
    ids: u64,
    offsets: u64,
    w13: u64,
    s13: u64,
    g13: u64,
    w2: u64,
    s2: u64,
    g2: u64,
    middle: u64,
    parts: u64,
}
const _: () = assert!(size_of::<RawQwenRows>() == 112 && std::mem::offset_of!(RawQwenRows, parts) == 104);

impl QwenRows {
    pub const NAME: &'static str = "experts_qwen_rows";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(8)), whole(1))])
    }

    /// So many bytes `w13` has; none if the numbers make no size.
    pub fn w13_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2), whole(128), whole(2048)])
    }

    /// So many bytes `s13` has; none if the numbers make no size.
    pub fn s13_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2), whole(128), whole(128)])
    }

    /// So many bytes `g13` has; none if the numbers make no size.
    pub fn g13_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2048), whole(128)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2048), whole(8)])
    }

    /// So many bytes `g2` has; none if the numbers make no size.
    pub fn g2_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(128)])
    }

    /// So many bytes `parts` has; none if the numbers make no size.
    pub fn parts_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 64..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows), 4)?;
        self.w13.takes("w13", Self::w13_bytes(), 16)?;
        self.s13.takes("s13", Self::s13_bytes(), 16)?;
        self.g13.takes("g13", Self::g13_bytes(), 4)?;
        self.w2.takes("w2", Self::w2_bytes(), 16)?;
        self.s2.takes("s2", Self::s2_bytes(), 16)?;
        self.g2.takes("g2", Self::g2_bytes(), 4)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows), 16)?;
        self.parts.takes("parts", Self::parts_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::In, "perm", self.perm.first(Self::perm_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "offsets", self.offsets.first(Self::offsets_bytes(self.rows))),
            (Use::In, "w13", self.w13.first(Self::w13_bytes())),
            (Use::In, "s13", self.s13.first(Self::s13_bytes())),
            (Use::In, "g13", self.g13.first(Self::g13_bytes())),
            (Use::In, "w2", self.w2.first(Self::w2_bytes())),
            (Use::In, "s2", self.s2.first(Self::s2_bytes())),
            (Use::In, "g2", self.g2.first(Self::g2_bytes())),
            (Use::Work, "middle", self.middle.first(Self::middle_bytes(self.rows))),
            (Use::Out, "parts", self.parts.first(Self::parts_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenRows> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenRows {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            weights: ground.address(self.weights)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            offsets: ground.address(self.offsets)?,
            w13: ground.address(self.w13)?,
            s13: ground.address(self.s13)?,
            g13: ground.address(self.g13)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            g2: ground.address(self.g2)?,
            middle: ground.address(self.middle)?,
            parts: ground.address(self.parts)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_rows)(&raw, queue) }, of.why)
    }
}

/// The eight routed experts of every row of a prompt on one card: what each of them adds to the row, as halves
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenRowsOne {
    /// 9..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: f32 [rows][8], at a multiple of 4
    pub weights: Spot,
    /// read: i32 [rows * 8], at a multiple of 4
    pub perm: Spot,
    /// read: i32 [rows * 8], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [(rows * 8) + 1], at a multiple of 4
    pub offsets: Spot,
    /// read: u4 [256][2][512][2048], at a multiple of 16. gate then up inside each expert
    pub w13: Spot,
    /// read: u8 [256][2][512][128], at a multiple of 16
    pub s13: Spot,
    /// read: f32 [256], at a multiple of 4. one common gate/up global per expert
    pub g13: Spot,
    /// read: u4 [256][2048][512], at a multiple of 16
    pub w2: Spot,
    /// read: u8 [256][2048][32], at a multiple of 16
    pub s2: Spot,
    /// read: f32 [256], at a multiple of 4
    pub g2: Spot,
    /// work space: half [rows][8][512], at a multiple of 16. SiLU(gate*x) * (up*x), no clamp
    pub middle: Spot,
    /// written: half [rows][8][2048], at a multiple of 16. experts qwen_shared_one adds them
    pub parts: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenRowsOne {
    rows: i32,
    hidden: u64,
    weights: u64,
    perm: u64,
    ids: u64,
    offsets: u64,
    w13: u64,
    s13: u64,
    g13: u64,
    w2: u64,
    s2: u64,
    g2: u64,
    middle: u64,
    parts: u64,
}
const _: () = assert!(size_of::<RawQwenRowsOne>() == 112 && std::mem::offset_of!(RawQwenRowsOne, parts) == 104);

impl QwenRowsOne {
    pub const NAME: &'static str = "experts_qwen_rows_one";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(8))])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(8)), whole(1))])
    }

    /// So many bytes `w13` has; none if the numbers make no size.
    pub fn w13_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2), whole(512), whole(2048)])
    }

    /// So many bytes `s13` has; none if the numbers make no size.
    pub fn s13_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2), whole(512), whole(128)])
    }

    /// So many bytes `g13` has; none if the numbers make no size.
    pub fn g13_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes() -> Option<u64> {
        bytes(4, &[whole(256), whole(2048), whole(512)])
    }

    /// So many bytes `s2` has; none if the numbers make no size.
    pub fn s2_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(2048), whole(32)])
    }

    /// So many bytes `g2` has; none if the numbers make no size.
    pub fn g2_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(512)])
    }

    /// So many bytes `parts` has; none if the numbers make no size.
    pub fn parts_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 9..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows), 4)?;
        self.w13.takes("w13", Self::w13_bytes(), 16)?;
        self.s13.takes("s13", Self::s13_bytes(), 16)?;
        self.g13.takes("g13", Self::g13_bytes(), 4)?;
        self.w2.takes("w2", Self::w2_bytes(), 16)?;
        self.s2.takes("s2", Self::s2_bytes(), 16)?;
        self.g2.takes("g2", Self::g2_bytes(), 4)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows), 16)?;
        self.parts.takes("parts", Self::parts_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::In, "perm", self.perm.first(Self::perm_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "offsets", self.offsets.first(Self::offsets_bytes(self.rows))),
            (Use::In, "w13", self.w13.first(Self::w13_bytes())),
            (Use::In, "s13", self.s13.first(Self::s13_bytes())),
            (Use::In, "g13", self.g13.first(Self::g13_bytes())),
            (Use::In, "w2", self.w2.first(Self::w2_bytes())),
            (Use::In, "s2", self.s2.first(Self::s2_bytes())),
            (Use::In, "g2", self.g2.first(Self::g2_bytes())),
            (Use::Work, "middle", self.middle.first(Self::middle_bytes(self.rows))),
            (Use::Out, "parts", self.parts.first(Self::parts_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenRowsOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenRowsOne {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            weights: ground.address(self.weights)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            offsets: ground.address(self.offsets)?,
            w13: ground.address(self.w13)?,
            s13: ground.address(self.s13)?,
            g13: ground.address(self.g13)?,
            w2: ground.address(self.w2)?,
            s2: ground.address(self.s2)?,
            g2: ground.address(self.g2)?,
            middle: ground.address(self.middle)?,
            parts: ground.address(self.parts)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_rows_one)(&raw, queue) }, of.why)
    }
}

/// Add the sigmoid-gated shared SwiGLU to the eight routed half contributions on one card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenSharedOne {
    /// 9..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [rows][8][2048], at a multiple of 16
    pub parts: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub gate: Spot,
    /// read: half [512][2048], at a multiple of 16
    pub up: Spot,
    /// read: half [2048][512], at a multiple of 16
    pub down: Spot,
    /// read: half [2048], at a multiple of 16. multiply shared output by sigmoid(dot(bypass,hidden))
    pub bypass: Spot,
    /// work space: half [rows][512], at a multiple of 16
    pub middle: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub result: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenSharedOne {
    rows: i32,
    hidden: u64,
    parts: u64,
    gate: u64,
    up: u64,
    down: u64,
    bypass: u64,
    middle: u64,
    result: u64,
}
const _: () = assert!(size_of::<RawQwenSharedOne>() == 72 && std::mem::offset_of!(RawQwenSharedOne, result) == 64);

impl QwenSharedOne {
    pub const NAME: &'static str = "experts_qwen_shared_one";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `parts` has; none if the numbers make no size.
    pub fn parts_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(2048)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(2048)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(512)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `result` has; none if the numbers make no size.
    pub fn result_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 9..=4096)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.parts.takes("parts", Self::parts_bytes(self.rows), 16)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows), 16)?;
        self.result.takes("result", Self::result_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "parts", self.parts.first(Self::parts_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes())),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "bypass", self.bypass.first(Self::bypass_bytes())),
            (Use::Work, "middle", self.middle.first(Self::middle_bytes(self.rows))),
            (Use::Out, "result", self.result.first(Self::result_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenSharedOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenSharedOne {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            parts: ground.address(self.parts)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            down: ground.address(self.down)?,
            bypass: ground.address(self.bypass)?,
            middle: ground.address(self.middle)?,
            result: ground.address(self.result)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_shared_one)(&raw, queue) }, of.why)
    }
}

/// Shared expert middle and bypass gain for one quarter of Qwen4 columns
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenShortGate {
    /// 65..=511
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [128][2048], at a multiple of 16
    pub gate: Spot,
    /// read: half [128][2048], at a multiple of 16
    pub up: Spot,
    /// read: half [2048], at a multiple of 16
    pub bypass: Spot,
    /// written: half [rows][128], at a multiple of 16
    pub middle: Spot,
    /// written: f32 [rows], at a multiple of 4
    pub gain: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenShortGate {
    rows: i32,
    hidden: u64,
    gate: u64,
    up: u64,
    bypass: u64,
    middle: u64,
    gain: u64,
}
const _: () = assert!(size_of::<RawQwenShortGate>() == 56 && std::mem::offset_of!(RawQwenShortGate, gain) == 48);

impl QwenShortGate {
    pub const NAME: &'static str = "experts_qwen_short_gate";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(16, &[whole(128), whole(2048)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(128), whole(2048)])
    }

    /// So many bytes `bypass` has; none if the numbers make no size.
    pub fn bypass_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// So many bytes `gain` has; none if the numbers make no size.
    pub fn gain_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 65..=511)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.bypass.takes("bypass", Self::bypass_bytes(), 16)?;
        self.middle.takes("middle", Self::middle_bytes(self.rows), 16)?;
        self.gain.takes("gain", Self::gain_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes())),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::In, "bypass", self.bypass.first(Self::bypass_bytes())),
            (Use::Out, "middle", self.middle.first(Self::middle_bytes(self.rows))),
            (Use::Out, "gain", self.gain.first(Self::gain_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenShortGate> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenShortGate {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            bypass: ground.address(self.bypass)?,
            middle: ground.address(self.middle)?,
            gain: ground.address(self.gain)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_short_gate)(&raw, queue) }, of.why)
    }
}

/// Six-row experts with one address per expert and an unchanged shared part
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedSix {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=6
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [384][5120][2], at a multiple of 16
    pub router: Spot,
    /// read: f32 [384], at a multiple of 16
    pub bias: Spot,
    /// read: f32 [6][80][32], at a multiple of 16
    pub sums: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub half: Spot,
    /// written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: u8 [384][1152][2560], at a multiple of 8
    pub up: Spot,
    /// read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh
    pub up_scale: Spot,
    /// read: u8 [384][5120][288], at a multiple of 8
    pub down: Spot,
    /// read: u64 [384][160][32], at a multiple of 8
    pub down_scale: Spot,
    /// read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up, in planes as attention.latent_query has them
    pub codes0: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high0: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [576][2560], at a multiple of 16
    pub codes1: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high1: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale1: Spot,
    /// read: u32 [160][18][32][4], at a multiple of 16. its third matrix
    pub low: Spot,
    /// read: f32 [160][18][32][2], at a multiple of 8. step * 2^130, offset
    pub step: Spot,
    /// read: u32 [160][18][32], at a multiple of 4
    pub top: Spot,
    /// written: f32 [5][6][384], at a multiple of 16. of a fifth of the places each
    pub scores: Spot,
    /// written: f32 [rows][6], at a multiple of 4
    pub weights: Spot,
    /// written: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// written: u32 [37][4], at a multiple of 16. the shared expert, then the chosen ones, ascending; how one is written: six.cu, Job
    pub jobs: Spot,
    /// read and written: u32 [64], at a multiple of 4. zero before and after
    pub work: Spot,
    /// written: half [42][1152], at a multiple of 4. a route's 576 gates, then what they pass on, in the jobs' order; from 36 on the shared expert's rows
    pub middle: Spot,
    /// written: half [rows * 6][5120], at a multiple of 4. not yet weighted
    pub routes: Spot,
    /// written: half [rows][5120], at a multiple of 4
    pub shared: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read: i32 [384], at a multiple of 4. -1 selects the original quarter, otherwise a place of the pool
    pub places: Spot,
    /// read: u8 [slots][4538368], at a multiple of 16. a place holds a quarter whole: up codes, up scales, down codes, down scales
    pub cache: Spot,
    /// written: u8 [36][4538368], at a multiple of 16. only the missing jobs, indexed by first route in sorted order
    pub carried: Spot,
}

#[repr(C)]
pub(crate) struct RawPlacedSix {
    status: u64,
    rows: i32,
    hidden: u64,
    router: u64,
    bias: u64,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
    up: u64,
    up_scale: u64,
    down: u64,
    down_scale: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    low: u64,
    step: u64,
    top: u64,
    scores: u64,
    weights: u64,
    ids: u64,
    jobs: u64,
    work: u64,
    middle: u64,
    routes: u64,
    shared: u64,
    slots: i32,
    places: u64,
    cache: u64,
    carried: u64,
}
const _: () = assert!(size_of::<RawPlacedSix>() == 272 && std::mem::offset_of!(RawPlacedSix, carried) == 264);

impl PlacedSix {
    pub const NAME: &'static str = "experts_placed_six";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(2)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(1152), whole(2560)])
    }

    /// So many bytes `up_scale` has; none if the numbers make no size.
    pub fn up_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(36), whole(8), whole(32)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(288)])
    }

    /// So many bytes `down_scale` has; none if the numbers make no size.
    pub fn down_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(160), whole(32)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(4)])
    }

    /// So many bytes `step` has; none if the numbers make no size.
    pub fn step_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(2)])
    }

    /// So many bytes `top` has; none if the numbers make no size.
    pub fn top_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(6), whole(384)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `jobs` has; none if the numbers make no size.
    pub fn jobs_bytes() -> Option<u64> {
        bytes(32, &[whole(37), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(64)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes() -> Option<u64> {
        bytes(16, &[whole(42), whole(1152)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `carried` has; none if the numbers make no size.
    pub fn carried_bytes() -> Option<u64> {
        bytes(8, &[whole(36), whole(4538368)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=6)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.half.takes("half", Self::half_bytes(), 256)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.up.takes("up", Self::up_bytes(), 8)?;
        self.up_scale.takes("up_scale", Self::up_scale_bytes(), 8)?;
        self.down.takes("down", Self::down_bytes(), 8)?;
        self.down_scale.takes("down_scale", Self::down_scale_bytes(), 8)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.high1.takes("high1", Self::high1_bytes(), 16)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.step.takes("step", Self::step_bytes(), 8)?;
        self.top.takes("top", Self::top_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.jobs.takes("jobs", Self::jobs_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 4)?;
        self.middle.takes("middle", Self::middle_bytes(), 4)?;
        self.routes.takes("routes", Self::routes_bytes(self.rows), 4)?;
        self.shared.takes("shared", Self::shared_bytes(self.rows), 4)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        self.carried.takes("carried", Self::carried_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "sums", self.sums.first(Self::sums_bytes())),
            (Use::In, "half", self.half.first(Self::half_bytes())),
            (Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::In, "up_scale", self.up_scale.first(Self::up_scale_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "down_scale", self.down_scale.first(Self::down_scale_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::In, "codes1", self.codes1.first(Self::codes1_bytes())),
            (Use::In, "high1", self.high1.first(Self::high1_bytes())),
            (Use::In, "scale1", self.scale1.first(Self::scale1_bytes())),
            (Use::In, "low", self.low.first(Self::low_bytes())),
            (Use::In, "step", self.step.first(Self::step_bytes())),
            (Use::In, "top", self.top.first(Self::top_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "jobs", self.jobs.first(Self::jobs_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::Out, "middle", self.middle.first(Self::middle_bytes())),
            (Use::Out, "routes", self.routes.first(Self::routes_bytes(self.rows))),
            (Use::Out, "shared", self.shared.first(Self::shared_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::Out, "carried", self.carried.first(Self::carried_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPlacedSix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPlacedSix {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            bias: ground.address(self.bias)?,
            sums: ground.address(self.sums)?,
            half: ground.address(self.half)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            up: ground.address(self.up)?,
            up_scale: ground.address(self.up_scale)?,
            down: ground.address(self.down)?,
            down_scale: ground.address(self.down_scale)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            high1: ground.address(self.high1)?,
            scale1: ground.address(self.scale1)?,
            low: ground.address(self.low)?,
            step: ground.address(self.step)?,
            top: ground.address(self.top)?,
            scores: ground.address(self.scores)?,
            weights: ground.address(self.weights)?,
            ids: ground.address(self.ids)?,
            jobs: ground.address(self.jobs)?,
            work: ground.address(self.work)?,
            middle: ground.address(self.middle)?,
            routes: ground.address(self.routes)?,
            shared: ground.address(self.shared)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            cache: ground.address(self.cache)?,
            carried: ground.address(self.carried)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.placed_six)(&raw, queue) }, of.why)
    }
}

/// Read the routed quarters from their original planes or their local slots
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedRead {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// read: u8 [384][1152][2560], at a multiple of 8
    pub gate: Spot,
    /// read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh
    pub gate_scale: Spot,
    /// read: u8 [384][5120][288], at a multiple of 8
    pub down: Spot,
    /// read: u64 [384][160][32], at a multiple of 8
    pub down_scale: Spot,
    /// written: u32 [1153][4], at a multiple of 16
    pub plan: Spot,
    /// written: u16 [rows][6], at a multiple of 16
    pub order: Spot,
    /// written: half [rows * 6][576], at a multiple of 16
    pub mid: Spot,
    /// written: half [rows * 6][5120], at a multiple of 8
    pub output: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read: i32 [384], at a multiple of 4. -1 selects the original quarter, otherwise a place of the pool
    pub places: Spot,
    /// read: u8 [slots][4538368], at a multiple of 16. a place holds a quarter whole: up codes, up scales, down codes, down scales
    pub cache: Spot,
}

#[repr(C)]
pub(crate) struct RawPlacedRead {
    status: u64,
    rows: i32,
    hidden: u64,
    ids: u64,
    gate: u64,
    gate_scale: u64,
    down: u64,
    down_scale: u64,
    plan: u64,
    order: u64,
    mid: u64,
    output: u64,
    slots: i32,
    places: u64,
    cache: u64,
}
const _: () = assert!(size_of::<RawPlacedRead>() == 120 && std::mem::offset_of!(RawPlacedRead, cache) == 112);

impl PlacedRead {
    pub const NAME: &'static str = "experts_placed_read";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(1152), whole(2560)])
    }

    /// So many bytes `gate_scale` has; none if the numbers make no size.
    pub fn gate_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(36), whole(8), whole(32)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(288)])
    }

    /// So many bytes `down_scale` has; none if the numbers make no size.
    pub fn down_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(160), whole(32)])
    }

    /// So many bytes `plan` has; none if the numbers make no size.
    pub fn plan_bytes() -> Option<u64> {
        bytes(32, &[whole(1153), whole(4)])
    }

    /// So many bytes `order` has; none if the numbers make no size.
    pub fn order_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(576)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 7..=4092)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gate.takes("gate", Self::gate_bytes(), 8)?;
        self.gate_scale.takes("gate_scale", Self::gate_scale_bytes(), 8)?;
        self.down.takes("down", Self::down_bytes(), 8)?;
        self.down_scale.takes("down_scale", Self::down_scale_bytes(), 8)?;
        self.plan.takes("plan", Self::plan_bytes(), 16)?;
        self.order.takes("order", Self::order_bytes(self.rows), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 8)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes())),
            (Use::In, "gate_scale", self.gate_scale.first(Self::gate_scale_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "down_scale", self.down_scale.first(Self::down_scale_bytes())),
            (Use::Out, "plan", self.plan.first(Self::plan_bytes())),
            (Use::Out, "order", self.order.first(Self::order_bytes(self.rows))),
            (Use::Out, "mid", self.mid.first(Self::mid_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPlacedRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPlacedRead {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            ids: ground.address(self.ids)?,
            gate: ground.address(self.gate)?,
            gate_scale: ground.address(self.gate_scale)?,
            down: ground.address(self.down)?,
            down_scale: ground.address(self.down_scale)?,
            plan: ground.address(self.plan)?,
            order: ground.address(self.order)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            cache: ground.address(self.cache)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.placed_read)(&raw, queue) }, of.why)
    }
}

/// Retain frequently chosen 1214 experts using the same recorded queue
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keep {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=33252. all the pieces of one layer: eight full ones, and the 512 to 515 rows that end a prompt
    pub rows: i32,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read and written: i32 [384], at a multiple of 4
    pub places: Spot,
    /// read and written: u32 [384], at a multiple of 4. per expert, one use adds 65536, retained fraction 1021/1024 per row
    pub history: Spot,
    /// work space: u32 [385][4], at a multiple of 16. count then one move per replaced slot
    pub moves: Spot,
    /// read and written: u8 [slots][4538368], at a multiple of 16
    pub cache: Spot,
    /// read: u8 [384][1152][2560], at a multiple of 8
    pub up: Spot,
    /// read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh
    pub up_scale: Spot,
    /// read: u8 [384][5120][288], at a multiple of 8
    pub down: Spot,
    /// read: u64 [384][160][32], at a multiple of 8
    pub down_scale: Spot,
}

#[repr(C)]
pub(crate) struct RawKeep {
    status: u64,
    rows: i32,
    ids: u64,
    slots: i32,
    places: u64,
    history: u64,
    moves: u64,
    cache: u64,
    up: u64,
    up_scale: u64,
    down: u64,
    down_scale: u64,
}
const _: () = assert!(size_of::<RawKeep>() == 96 && std::mem::offset_of!(RawKeep, down_scale) == 88);

impl Keep {
    pub const NAME: &'static str = "experts_keep";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `moves` has; none if the numbers make no size.
    pub fn moves_bytes() -> Option<u64> {
        bytes(32, &[whole(385), whole(4)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(1152), whole(2560)])
    }

    /// So many bytes `up_scale` has; none if the numbers make no size.
    pub fn up_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(36), whole(8), whole(32)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(288)])
    }

    /// So many bytes `down_scale` has; none if the numbers make no size.
    pub fn down_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(160), whole(32)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=33252)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.history.takes("history", Self::history_bytes(), 4)?;
        self.moves.takes("moves", Self::moves_bytes(), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        self.up.takes("up", Self::up_bytes(), 8)?;
        self.up_scale.takes("up_scale", Self::up_scale_bytes(), 8)?;
        self.down.takes("down", Self::down_bytes(), 8)?;
        self.down_scale.takes("down_scale", Self::down_scale_bytes(), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::InOut, "places", self.places.first(Self::places_bytes())),
            (Use::InOut, "history", self.history.first(Self::history_bytes())),
            (Use::Work, "moves", self.moves.first(Self::moves_bytes())),
            (Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::In, "up_scale", self.up_scale.first(Self::up_scale_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "down_scale", self.down_scale.first(Self::down_scale_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawKeep> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawKeep {
            status: ground.address(self.status)?,
            rows: self.rows,
            ids: ground.address(self.ids)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            history: ground.address(self.history)?,
            moves: ground.address(self.moves)?,
            cache: ground.address(self.cache)?,
            up: ground.address(self.up)?,
            up_scale: ground.address(self.up_scale)?,
            down: ground.address(self.down)?,
            down_scale: ground.address(self.down_scale)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.keep)(&raw, queue) }, of.why)
    }
}

/// Retain the quarters fetched by the current write without reading the host twice
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeepSix {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=6
    pub rows: i32,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read and written: i32 [384], at a multiple of 4
    pub places: Spot,
    /// read and written: u32 [384], at a multiple of 4
    pub history: Spot,
    /// work space: u32 [385][4], at a multiple of 16
    pub moves: Spot,
    /// read and written: u8 [slots][4538368], at a multiple of 16
    pub cache: Spot,
    /// read: u8 [36][4538368], at a multiple of 16
    pub carried: Spot,
}

#[repr(C)]
pub(crate) struct RawKeepSix {
    status: u64,
    rows: i32,
    ids: u64,
    slots: i32,
    places: u64,
    history: u64,
    moves: u64,
    cache: u64,
    carried: u64,
}
const _: () = assert!(size_of::<RawKeepSix>() == 72 && std::mem::offset_of!(RawKeepSix, carried) == 64);

impl KeepSix {
    pub const NAME: &'static str = "experts_keep_six";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `moves` has; none if the numbers make no size.
    pub fn moves_bytes() -> Option<u64> {
        bytes(32, &[whole(385), whole(4)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `carried` has; none if the numbers make no size.
    pub fn carried_bytes() -> Option<u64> {
        bytes(8, &[whole(36), whole(4538368)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=6)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.history.takes("history", Self::history_bytes(), 4)?;
        self.moves.takes("moves", Self::moves_bytes(), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        self.carried.takes("carried", Self::carried_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::InOut, "places", self.places.first(Self::places_bytes())),
            (Use::InOut, "history", self.history.first(Self::history_bytes())),
            (Use::Work, "moves", self.moves.first(Self::moves_bytes())),
            (Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::In, "carried", self.carried.first(Self::carried_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawKeepSix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawKeepSix {
            status: ground.address(self.status)?,
            rows: self.rows,
            ids: ground.address(self.ids)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            history: ground.address(self.history)?,
            moves: ground.address(self.moves)?,
            cache: ground.address(self.cache)?,
            carried: ground.address(self.carried)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.keep_six)(&raw, queue) }, of.why)
    }
}

/// Take the lent places from the experts that a card has put there while it read
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Forget {
    /// 384..=15360. 384 a layer
    pub count: i32,
    /// 1..=15360. the lent places have the numbers before this one
    pub own: i32,
    /// read and written: i32 [count], at a multiple of 4. whoever lies there is nowhere from now on
    pub places: Spot,
}

#[repr(C)]
pub(crate) struct RawForget {
    count: i32,
    own: i32,
    places: u64,
}
const _: () = assert!(size_of::<RawForget>() == 16 && std::mem::offset_of!(RawForget, places) == 8);

impl Forget {
    pub const NAME: &'static str = "experts_forget";

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(count: i32) -> Option<u64> {
        bytes(32, &[whole(count)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("count", &[self.count], 384..=15360)?;
        range("own", &[self.own], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(self.count), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "places", self.places.first(Self::places_bytes(self.count))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawForget> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawForget {
            count: self.count,
            own: self.own,
            places: ground.address(self.places)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.forget)(&raw, queue) }, of.why)
    }
}

/// Time sixteen expert quarters from the pinned planes during board warm-up
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeRead {
    /// 0..=3
    pub rank: i32,
    /// read: u8 [16][4538368], at a multiple of 16
    pub source: Spot,
    /// work space: u64 [1], at a multiple of 8
    pub ticks: Spot,
    /// written: u8 [16][4538368], at a multiple of 16
    pub copy: Spot,
    /// read and written: u32 [4], at a multiple of 4. microseconds for one quarter, one writer per rank
    pub times: Spot,
}

#[repr(C)]
pub(crate) struct RawTimeRead {
    rank: i32,
    source: u64,
    ticks: u64,
    copy: u64,
    times: u64,
}
const _: () = assert!(size_of::<RawTimeRead>() == 40 && std::mem::offset_of!(RawTimeRead, times) == 32);

impl TimeRead {
    pub const NAME: &'static str = "experts_time_read";

    /// So many bytes `source` has; none if the numbers make no size.
    pub fn source_bytes() -> Option<u64> {
        bytes(8, &[whole(16), whole(4538368)])
    }

    /// So many bytes `ticks` has; none if the numbers make no size.
    pub fn ticks_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `copy` has; none if the numbers make no size.
    pub fn copy_bytes() -> Option<u64> {
        bytes(8, &[whole(16), whole(4538368)])
    }

    /// So many bytes `times` has; none if the numbers make no size.
    pub fn times_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        self.source.takes("source", Self::source_bytes(), 16)?;
        self.ticks.takes("ticks", Self::ticks_bytes(), 8)?;
        self.copy.takes("copy", Self::copy_bytes(), 16)?;
        self.times.takes("times", Self::times_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "source", self.source.first(Self::source_bytes())),
            (Use::Work, "ticks", self.ticks.first(Self::ticks_bytes())),
            (Use::Out, "copy", self.copy.first(Self::copy_bytes())),
            (Use::InOut, "times", self.times.first(Self::times_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTimeRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTimeRead {
            rank: self.rank,
            source: ground.address(self.source)?,
            ticks: ground.address(self.ticks)?,
            copy: ground.address(self.copy)?,
            times: ground.address(self.times)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.time_read)(&raw, queue) }, of.why)
    }
}

/// Assign the cheapest missing experts to the processor before arrivals start
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitRead {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 7..=4092
    pub rows: i32,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [384], at a multiple of 4
    pub places: Spot,
    /// read: u32 [4], at a multiple of 4. microseconds for 1, 4, 16 and 64 rows
    pub processor: Spot,
    /// read: u32 [4], at a multiple of 4. one time per rank on this board
    pub links: Spot,
    /// written: u32 [386], at a multiple of 4
    pub selected: Spot,
}

#[repr(C)]
pub(crate) struct RawSplitRead {
    status: u64,
    rows: i32,
    ids: u64,
    places: u64,
    processor: u64,
    links: u64,
    selected: u64,
}
const _: () = assert!(size_of::<RawSplitRead>() == 56 && std::mem::offset_of!(RawSplitRead, selected) == 48);

impl SplitRead {
    pub const NAME: &'static str = "experts_split_read";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `processor` has; none if the numbers make no size.
    pub fn processor_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `links` has; none if the numbers make no size.
    pub fn links_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(386)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 7..=4092)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.processor.takes("processor", Self::processor_bytes(), 4)?;
        self.links.takes("links", Self::links_bytes(), 4)?;
        self.selected.takes("selected", Self::selected_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes())),
            (Use::In, "processor", self.processor.first(Self::processor_bytes())),
            (Use::In, "links", self.links.first(Self::links_bytes())),
            (Use::Out, "selected", self.selected.first(Self::selected_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSplitRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSplitRead {
            status: ground.address(self.status)?,
            rows: self.rows,
            ids: ground.address(self.ids)?,
            places: ground.address(self.places)?,
            processor: ground.address(self.processor)?,
            links: ground.address(self.links)?,
            selected: ground.address(self.selected)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.split_read)(&raw, queue) }, of.why)
    }
}

/// Fill selected slots beside the resident gate strips, then read the remaining tiles
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefetchRead {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// read: u8 [384][1152][2560], at a multiple of 8
    pub gate: Spot,
    /// read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh
    pub gate_scale: Spot,
    /// read: u8 [384][5120][288], at a multiple of 8
    pub down: Spot,
    /// read: u64 [384][160][32], at a multiple of 8
    pub down_scale: Spot,
    /// written: u32 [1153][4], at a multiple of 16
    pub plan: Spot,
    /// written: u16 [rows][6], at a multiple of 16
    pub order: Spot,
    /// written: half [rows * 6][576], at a multiple of 16
    pub mid: Spot,
    /// written: half [rows * 6][5120], at a multiple of 8
    pub output: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read and written: i32 [384], at a multiple of 4. -1 selects the original quarter, otherwise a place of the pool
    pub places: Spot,
    /// read and written: u8 [slots][4538368], at a multiple of 16. a place holds a quarter whole: up codes, up scales, down codes, down scales
    pub cache: Spot,
    /// read and written: u32 [384], at a multiple of 4
    pub history: Spot,
    /// read: u32 [386], at a multiple of 4; may be missing. zero the processor's routes, count every visit
    pub selected: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawPrefetchRead {
    status: u64,
    rows: i32,
    hidden: u64,
    ids: u64,
    gate: u64,
    gate_scale: u64,
    down: u64,
    down_scale: u64,
    plan: u64,
    order: u64,
    mid: u64,
    output: u64,
    slots: i32,
    places: u64,
    cache: u64,
    history: u64,
    selected: u64,
}
const _: () = assert!(size_of::<RawPrefetchRead>() == 136 && std::mem::offset_of!(RawPrefetchRead, selected) == 128);

impl PrefetchRead {
    pub const NAME: &'static str = "experts_prefetch_read";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(1152), whole(2560)])
    }

    /// So many bytes `gate_scale` has; none if the numbers make no size.
    pub fn gate_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(36), whole(8), whole(32)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(288)])
    }

    /// So many bytes `down_scale` has; none if the numbers make no size.
    pub fn down_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(160), whole(32)])
    }

    /// So many bytes `plan` has; none if the numbers make no size.
    pub fn plan_bytes() -> Option<u64> {
        bytes(32, &[whole(1153), whole(4)])
    }

    /// So many bytes `order` has; none if the numbers make no size.
    pub fn order_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(576)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(386)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 7..=4092)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gate.takes("gate", Self::gate_bytes(), 8)?;
        self.gate_scale.takes("gate_scale", Self::gate_scale_bytes(), 8)?;
        self.down.takes("down", Self::down_bytes(), 8)?;
        self.down_scale.takes("down_scale", Self::down_scale_bytes(), 8)?;
        self.plan.takes("plan", Self::plan_bytes(), 16)?;
        self.order.takes("order", Self::order_bytes(self.rows), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 8)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        self.history.takes("history", Self::history_bytes(), 4)?;
        self.selected.map_or(Ok(()), |spot| spot.takes("selected", Self::selected_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes()))),
            Some((Use::In, "gate_scale", self.gate_scale.first(Self::gate_scale_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "down_scale", self.down_scale.first(Self::down_scale_bytes()))),
            Some((Use::Out, "plan", self.plan.first(Self::plan_bytes()))),
            Some((Use::Out, "order", self.order.first(Self::order_bytes(self.rows)))),
            Some((Use::Out, "mid", self.mid.first(Self::mid_bytes(self.rows)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows)))),
            Some((Use::InOut, "places", self.places.first(Self::places_bytes()))),
            Some((Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.slots)))),
            Some((Use::InOut, "history", self.history.first(Self::history_bytes()))),
            self.selected.map(|spot| (Use::In, "selected", spot.first(Self::selected_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPrefetchRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPrefetchRead {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            ids: ground.address(self.ids)?,
            gate: ground.address(self.gate)?,
            gate_scale: ground.address(self.gate_scale)?,
            down: ground.address(self.down)?,
            down_scale: ground.address(self.down_scale)?,
            plan: ground.address(self.plan)?,
            order: ground.address(self.order)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            cache: ground.address(self.cache)?,
            history: ground.address(self.history)?,
            selected: self.selected.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.prefetch_read)(&raw, queue) }, of.why)
    }
}

/// Split the remaining misses, optionally forecast the next bank
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitSweep {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 14..=12276
    pub rows: i32,
    /// 0..=19
    pub layer: i32,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [384], at a multiple of 4
    pub places: Spot,
    /// read: u32 [384], at a multiple of 4
    pub history: Spot,
    /// read: i32 [385], at a multiple of 4. current bank's tag and 384 positions
    pub active: Spot,
    /// read: i32 [384], at a multiple of 4; may be missing
    pub future_places: Option<Spot>,
    /// read: u32 [384], at a multiple of 4; may be missing
    pub future_history: Option<Spot>,
    /// read: u16 [20][384], at a multiple of 16; may be missing. two alternating banks only
    pub priority: Option<Spot>,
    /// read: u32 [4], at a multiple of 4
    pub processor: Spot,
    /// read: u32 [4], at a multiple of 4
    pub links: Spot,
    /// written: u32 [770], at a multiple of 4. current flags, compact row count, ticket, next flags
    pub selected: Spot,
}

#[repr(C)]
pub(crate) struct RawSplitSweep {
    status: u64,
    rows: i32,
    layer: i32,
    ids: u64,
    places: u64,
    history: u64,
    active: u64,
    future_places: u64,
    future_history: u64,
    priority: u64,
    processor: u64,
    links: u64,
    selected: u64,
}
const _: () = assert!(size_of::<RawSplitSweep>() == 96 && std::mem::offset_of!(RawSplitSweep, selected) == 88);

impl SplitSweep {
    pub const NAME: &'static str = "experts_split_sweep";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `active` has; none if the numbers make no size.
    pub fn active_bytes() -> Option<u64> {
        bytes(32, &[whole(385)])
    }

    /// So many bytes `future_places` has; none if the numbers make no size.
    pub fn future_places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `future_history` has; none if the numbers make no size.
    pub fn future_history_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `priority` has; none if the numbers make no size.
    pub fn priority_bytes() -> Option<u64> {
        bytes(16, &[whole(20), whole(384)])
    }

    /// So many bytes `processor` has; none if the numbers make no size.
    pub fn processor_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `links` has; none if the numbers make no size.
    pub fn links_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(770)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 14..=12276)?;
        range("layer", &[self.layer], 0..=19)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.history.takes("history", Self::history_bytes(), 4)?;
        self.active.takes("active", Self::active_bytes(), 4)?;
        self.future_places.map_or(Ok(()), |spot| spot.takes("future_places", Self::future_places_bytes(), 4))?;
        self.future_history.map_or(Ok(()), |spot| spot.takes("future_history", Self::future_history_bytes(), 4))?;
        self.priority.map_or(Ok(()), |spot| spot.takes("priority", Self::priority_bytes(), 16))?;
        self.processor.takes("processor", Self::processor_bytes(), 4)?;
        self.links.takes("links", Self::links_bytes(), 4)?;
        self.selected.takes("selected", Self::selected_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::In, "places", self.places.first(Self::places_bytes()))),
            Some((Use::In, "history", self.history.first(Self::history_bytes()))),
            Some((Use::In, "active", self.active.first(Self::active_bytes()))),
            self.future_places.map(|spot| (Use::In, "future_places", spot.first(Self::future_places_bytes()))),
            self.future_history.map(|spot| (Use::In, "future_history", spot.first(Self::future_history_bytes()))),
            self.priority.map(|spot| (Use::In, "priority", spot.first(Self::priority_bytes()))),
            Some((Use::In, "processor", self.processor.first(Self::processor_bytes()))),
            Some((Use::In, "links", self.links.first(Self::links_bytes()))),
            Some((Use::Out, "selected", self.selected.first(Self::selected_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSplitSweep> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSplitSweep {
            status: ground.address(self.status)?,
            rows: self.rows,
            layer: self.layer,
            ids: ground.address(self.ids)?,
            places: ground.address(self.places)?,
            history: ground.address(self.history)?,
            active: ground.address(self.active)?,
            future_places: self.future_places.map_or(Ok(0), |spot| ground.address(spot))?,
            future_history: self.future_history.map_or(Ok(0), |spot| ground.address(spot))?,
            priority: self.priority.map_or(Ok(0), |spot| ground.address(spot))?,
            processor: ground.address(self.processor)?,
            links: ground.address(self.links)?,
            selected: ground.address(self.selected)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.split_sweep)(&raw, queue) }, of.why)
    }
}

/// Pack only participating rows into the first rank's mailbox
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepSend {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 14..=12276
    pub rows: i32,
    /// 0..=19
    pub layer: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [rows][6], at a multiple of 4
    pub gains: Spot,
    /// read and written: u32 [22020096], at a multiple of 16
    pub mail: Spot,
    /// read and written: u32 [770], at a multiple of 4
    pub selected: Spot,
    /// written: i32 [rows], at a multiple of 4
    pub offsets: Spot,
}

#[repr(C)]
pub(crate) struct RawSweepSend {
    status: u64,
    rows: i32,
    layer: i32,
    hidden: u64,
    ids: u64,
    gains: u64,
    mail: u64,
    selected: u64,
    offsets: u64,
}
const _: () = assert!(size_of::<RawSweepSend>() == 64 && std::mem::offset_of!(RawSweepSend, offsets) == 56);

impl SweepSend {
    pub const NAME: &'static str = "experts_sweep_send";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(32, &[whole(22020096)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(770)])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 14..=12276)?;
        range("layer", &[self.layer], 0..=19)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.selected.takes("selected", Self::selected_bytes(), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::InOut, "selected", self.selected.first(Self::selected_bytes())),
            (Use::Out, "offsets", self.offsets.first(Self::offsets_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSweepSend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSweepSend {
            status: ground.address(self.status)?,
            rows: self.rows,
            layer: self.layer,
            hidden: ground.address(self.hidden)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
            mail: ground.address(self.mail)?,
            selected: ground.address(self.selected)?,
            offsets: ground.address(self.offsets)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sweep_send)(&raw, queue) }, of.why)
    }
}

/// Add one piece of the processor reply to its shared expert
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepSum {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 7..=4092
    pub rows: i32,
    /// read: u32 [22020096], at a multiple of 16
    pub mail: Spot,
    /// read: u32 [770], at a multiple of 4
    pub selected: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub offsets: Spot,
    /// read and written: half [rows][5120], at a multiple of 4
    pub sum: Spot,
}

#[repr(C)]
pub(crate) struct RawSweepSum {
    status: u64,
    rows: i32,
    mail: u64,
    selected: u64,
    offsets: u64,
    sum: u64,
}
const _: () = assert!(size_of::<RawSweepSum>() == 48 && std::mem::offset_of!(RawSweepSum, sum) == 40);

impl SweepSum {
    pub const NAME: &'static str = "experts_sweep_sum";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(32, &[whole(22020096)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(770)])
    }

    /// So many bytes `offsets` has; none if the numbers make no size.
    pub fn offsets_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `sum` has; none if the numbers make no size.
    pub fn sum_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 7..=4092)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.selected.takes("selected", Self::selected_bytes(), 4)?;
        self.offsets.takes("offsets", Self::offsets_bytes(self.rows), 4)?;
        self.sum.takes("sum", Self::sum_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "mail", self.mail.first(Self::mail_bytes())),
            (Use::In, "selected", self.selected.first(Self::selected_bytes())),
            (Use::In, "offsets", self.offsets.first(Self::offsets_bytes(self.rows))),
            (Use::InOut, "sum", self.sum.first(Self::sum_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSweepSum> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSweepSum {
            status: ground.address(self.status)?,
            rows: self.rows,
            mail: ground.address(self.mail)?,
            selected: ground.address(self.selected)?,
            offsets: ground.address(self.offsets)?,
            sum: ground.address(self.sum)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sweep_sum)(&raw, queue) }, of.why)
    }
}

/// Give places to the experts that the routed rows miss, then to those the next rows are likely to miss
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BankChoose {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=39
    pub layer: i32,
    /// 0..=8. its attention is about to start. 0: the layer's first choice, what was sent for it already stays
    pub piece: i32,
    /// 8..=33252. of all pieces
    pub rows: i32,
    /// 0..=33251. the rows from here to `routed` were routed since the choice before
    pub first: i32,
    /// 0..=33252
    pub routed: i32,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read: i32 [384], at a multiple of 4
    pub places: Spot,
    /// read: u32 [384], at a multiple of 4
    pub history: Spot,
    /// 0..=384. so many at most
    pub quota: i32,
    /// 1..=384
    pub width: i32,
    /// read and written: i32 [2312], at a multiple of 16. bank.cuh, Table
    pub table: Spot,
    /// written: i32 [770], at a multiple of 8. how many, nothing, then expert and place of each
    pub arrivals: Spot,
}

#[repr(C)]
pub(crate) struct RawBankChoose {
    status: u64,
    layer: i32,
    piece: i32,
    rows: i32,
    first: i32,
    routed: i32,
    ids: u64,
    slots: i32,
    places: u64,
    history: u64,
    quota: i32,
    width: i32,
    table: u64,
    arrivals: u64,
}
const _: () = assert!(size_of::<RawBankChoose>() == 88 && std::mem::offset_of!(RawBankChoose, arrivals) == 80);

impl BankChoose {
    pub const NAME: &'static str = "experts_bank_choose";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(32, &[whole(2312)])
    }

    /// So many bytes `arrivals` has; none if the numbers make no size.
    pub fn arrivals_bytes() -> Option<u64> {
        bytes(32, &[whole(770)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("layer", &[self.layer], 0..=39)?;
        range("piece", &[self.piece], 0..=8)?;
        range("rows", &[self.rows], 8..=33252)?;
        range("first", &[self.first], 0..=33251)?;
        range("routed", &[self.routed], 0..=33252)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.history.takes("history", Self::history_bytes(), 4)?;
        range("quota", &[self.quota], 0..=384)?;
        range("width", &[self.width], 1..=384)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.arrivals.takes("arrivals", Self::arrivals_bytes(), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes())),
            (Use::In, "history", self.history.first(Self::history_bytes())),
            (Use::InOut, "table", self.table.first(Self::table_bytes())),
            (Use::Out, "arrivals", self.arrivals.first(Self::arrivals_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBankChoose> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBankChoose {
            status: ground.address(self.status)?,
            layer: self.layer,
            piece: self.piece,
            rows: self.rows,
            first: self.first,
            routed: self.routed,
            ids: ground.address(self.ids)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            history: ground.address(self.history)?,
            quota: self.quota,
            width: self.width,
            table: ground.address(self.table)?,
            arrivals: ground.address(self.arrivals)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.bank_choose)(&raw, queue) }, of.why)
    }
}

/// Fill a borrowed layer's places from its current directory
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Refill {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 9..=39
    pub layer: i32,
    /// 1..=15360
    pub slots: i32,
    /// read: u8 [384][4538368], at a multiple of 16
    pub source: Spot,
    /// read: i32 [384], at a multiple of 4
    pub places: Spot,
    /// read and written: u8 [slots][4538368], at a multiple of 16
    pub cache: Spot,
}

#[repr(C)]
pub(crate) struct RawRefill {
    status: u64,
    layer: i32,
    slots: i32,
    source: u64,
    places: u64,
    cache: u64,
}
const _: () = assert!(size_of::<RawRefill>() == 40 && std::mem::offset_of!(RawRefill, cache) == 32);

impl Refill {
    pub const NAME: &'static str = "experts_refill";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `source` has; none if the numbers make no size.
    pub fn source_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(4538368)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("layer", &[self.layer], 9..=39)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.source.takes("source", Self::source_bytes(), 16)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "source", self.source.first(Self::source_bytes())),
            (Use::In, "places", self.places.first(Self::places_bytes())),
            (Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.slots))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRefill> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRefill {
            status: ground.address(self.status)?,
            layer: self.layer,
            slots: self.slots,
            source: ground.address(self.source)?,
            places: ground.address(self.places)?,
            cache: ground.address(self.cache)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.refill)(&raw, queue) }, of.why)
    }
}

/// Bring arrivals. The runner has the copy engine do it, on a queue beside the main one
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BankBring {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=2. 0: up, 1: down, 2: both
    pub half: i32,
    /// 0..=1. 1: their places are free when all that stands before this in the main queue is done, 0: when they were chosen
    pub behind: i32,
    /// read: u8 [384][4538368], at a multiple of 16. up codes, up scales, down codes, down scales
    pub source: Spot,
    /// 1..=384
    pub width: i32,
    /// read: i32 [770], at a multiple of 8
    pub arrivals: Spot,
    /// read and written: u8 [width][4538368], at a multiple of 16. the same four planes
    pub pool: Spot,
}

#[repr(C)]
pub(crate) struct RawBankBring {
    status: u64,
    half: i32,
    behind: i32,
    source: u64,
    width: i32,
    arrivals: u64,
    pool: u64,
}
const _: () = assert!(size_of::<RawBankBring>() == 48 && std::mem::offset_of!(RawBankBring, pool) == 40);

impl BankBring {
    pub const NAME: &'static str = "experts_bank_bring";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `source` has; none if the numbers make no size.
    pub fn source_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(4538368)])
    }

    /// So many bytes `arrivals` has; none if the numbers make no size.
    pub fn arrivals_bytes() -> Option<u64> {
        bytes(32, &[whole(770)])
    }

    /// So many bytes `pool` has; none if the numbers make no size.
    pub fn pool_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(width), whole(4538368)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("half", &[self.half], 0..=2)?;
        range("behind", &[self.behind], 0..=1)?;
        self.source.takes("source", Self::source_bytes(), 16)?;
        range("width", &[self.width], 1..=384)?;
        self.arrivals.takes("arrivals", Self::arrivals_bytes(), 8)?;
        self.pool.takes("pool", Self::pool_bytes(self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "source", self.source.first(Self::source_bytes())),
            (Use::In, "arrivals", self.arrivals.first(Self::arrivals_bytes())),
            (Use::InOut, "pool", self.pool.first(Self::pool_bytes(self.width))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBankBring> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBankBring {
            status: ground.address(self.status)?,
            half: self.half,
            behind: self.behind,
            source: ground.address(self.source)?,
            width: self.width,
            arrivals: ground.address(self.arrivals)?,
            pool: ground.address(self.pool)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.bank_bring)(&raw, queue) }, of.why)
    }
}

/// What a layer's rows still miss after the last routing, and the tiles of its products
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BankRest {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=39
    pub layer: i32,
    /// 8..=33252
    pub rows: i32,
    /// 0..=33251. the rows from here on were routed since the choice before
    pub first: i32,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read: i32 [384], at a multiple of 4
    pub places: Spot,
    /// read: u32 [384], at a multiple of 4
    pub history: Spot,
    /// 1..=384
    pub width: i32,
    /// read and written: i32 [2312], at a multiple of 16
    pub table: Spot,
    /// written: i32 [770], at a multiple of 8. the last ones
    pub arrivals: Spot,
    /// read: u32 [384], at a multiple of 4; may be missing. not zero: the processor computes this expert's rows
    pub selected: Option<Spot>,
    /// written: u32 [5760][4], at a multiple of 16
    pub plan: Spot,
    /// written: u32 [rows][6], at a multiple of 16
    pub order: Spot,
}

#[repr(C)]
pub(crate) struct RawBankRest {
    status: u64,
    layer: i32,
    rows: i32,
    first: i32,
    ids: u64,
    slots: i32,
    places: u64,
    history: u64,
    width: i32,
    table: u64,
    arrivals: u64,
    selected: u64,
    plan: u64,
    order: u64,
}
const _: () = assert!(size_of::<RawBankRest>() == 104 && std::mem::offset_of!(RawBankRest, order) == 96);

impl BankRest {
    pub const NAME: &'static str = "experts_bank_rest";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(32, &[whole(2312)])
    }

    /// So many bytes `arrivals` has; none if the numbers make no size.
    pub fn arrivals_bytes() -> Option<u64> {
        bytes(32, &[whole(770)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `plan` has; none if the numbers make no size.
    pub fn plan_bytes() -> Option<u64> {
        bytes(32, &[whole(5760), whole(4)])
    }

    /// So many bytes `order` has; none if the numbers make no size.
    pub fn order_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("layer", &[self.layer], 0..=39)?;
        range("rows", &[self.rows], 8..=33252)?;
        range("first", &[self.first], 0..=33251)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.history.takes("history", Self::history_bytes(), 4)?;
        range("width", &[self.width], 1..=384)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.arrivals.takes("arrivals", Self::arrivals_bytes(), 8)?;
        self.selected.map_or(Ok(()), |spot| spot.takes("selected", Self::selected_bytes(), 4))?;
        self.plan.takes("plan", Self::plan_bytes(), 16)?;
        self.order.takes("order", Self::order_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::In, "places", self.places.first(Self::places_bytes()))),
            Some((Use::In, "history", self.history.first(Self::history_bytes()))),
            Some((Use::InOut, "table", self.table.first(Self::table_bytes()))),
            Some((Use::Out, "arrivals", self.arrivals.first(Self::arrivals_bytes()))),
            self.selected.map(|spot| (Use::In, "selected", spot.first(Self::selected_bytes()))),
            Some((Use::Out, "plan", self.plan.first(Self::plan_bytes()))),
            Some((Use::Out, "order", self.order.first(Self::order_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBankRest> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBankRest {
            status: ground.address(self.status)?,
            layer: self.layer,
            rows: self.rows,
            first: self.first,
            ids: ground.address(self.ids)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            history: ground.address(self.history)?,
            width: self.width,
            table: ground.address(self.table)?,
            arrivals: ground.address(self.arrivals)?,
            selected: self.selected.map_or(Ok(0), |spot| ground.address(spot))?,
            plan: ground.address(self.plan)?,
            order: ground.address(self.order)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.bank_rest)(&raw, queue) }, of.why)
    }
}

/// The first products of the experts that are there, or of the last arrivals
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BankGate {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=1
    pub late: i32,
    /// 8..=33252
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read and written: u32 [5760][4], at a multiple of 16
    pub plan: Spot,
    /// read: u32 [rows][6], at a multiple of 16
    pub order: Spot,
    /// read and written: half [rows * 6][576], at a multiple of 16
    pub mid: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read: u8 [slots][4538368], at a multiple of 16
    pub cache: Spot,
    /// 1..=384
    pub width: i32,
    /// read: u8 [width][4538368], at a multiple of 16
    pub pool: Spot,
}

#[repr(C)]
pub(crate) struct RawBankGate {
    status: u64,
    late: i32,
    rows: i32,
    hidden: u64,
    plan: u64,
    order: u64,
    mid: u64,
    slots: i32,
    cache: u64,
    width: i32,
    pool: u64,
}
const _: () = assert!(size_of::<RawBankGate>() == 80 && std::mem::offset_of!(RawBankGate, pool) == 72);

impl BankGate {
    pub const NAME: &'static str = "experts_bank_gate";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `plan` has; none if the numbers make no size.
    pub fn plan_bytes() -> Option<u64> {
        bytes(32, &[whole(5760), whole(4)])
    }

    /// So many bytes `order` has; none if the numbers make no size.
    pub fn order_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(576)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `pool` has; none if the numbers make no size.
    pub fn pool_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(width), whole(4538368)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("late", &[self.late], 0..=1)?;
        range("rows", &[self.rows], 8..=33252)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.plan.takes("plan", Self::plan_bytes(), 16)?;
        self.order.takes("order", Self::order_bytes(self.rows), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        range("width", &[self.width], 1..=384)?;
        self.pool.takes("pool", Self::pool_bytes(self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::InOut, "plan", self.plan.first(Self::plan_bytes())),
            (Use::In, "order", self.order.first(Self::order_bytes(self.rows))),
            (Use::InOut, "mid", self.mid.first(Self::mid_bytes(self.rows))),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::In, "pool", self.pool.first(Self::pool_bytes(self.width))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBankGate> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBankGate {
            status: ground.address(self.status)?,
            late: self.late,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            plan: ground.address(self.plan)?,
            order: ground.address(self.order)?,
            mid: ground.address(self.mid)?,
            slots: self.slots,
            cache: ground.address(self.cache)?,
            width: self.width,
            pool: ground.address(self.pool)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.bank_gate)(&raw, queue) }, of.why)
    }
}

/// The second products of all, in bands of columns, and the weighted sum of every row
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BankDown {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 8..=33252
    pub rows: i32,
    /// written: half [rows][5120], at a multiple of 16. weighted routes, rounded before the shared expert
    pub hidden: Spot,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [rows][6], at a multiple of 4
    pub gains: Spot,
    /// read and written: u32 [5760][4], at a multiple of 16
    pub plan: Spot,
    /// read: u32 [rows][6], at a multiple of 16
    pub order: Spot,
    /// read: half [rows * 6][576], at a multiple of 16
    pub mid: Spot,
    /// work space: half [rows * 6][256], at a multiple of 16
    pub band: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read: u8 [slots][4538368], at a multiple of 16
    pub cache: Spot,
    /// 1..=384
    pub width: i32,
    /// read: u8 [width][4538368], at a multiple of 16
    pub pool: Spot,
    /// read: u32 [384], at a multiple of 4; may be missing
    pub selected: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawBankDown {
    status: u64,
    rows: i32,
    hidden: u64,
    ids: u64,
    gains: u64,
    plan: u64,
    order: u64,
    mid: u64,
    band: u64,
    slots: i32,
    cache: u64,
    width: i32,
    pool: u64,
    selected: u64,
}
const _: () = assert!(size_of::<RawBankDown>() == 112 && std::mem::offset_of!(RawBankDown, selected) == 104);

impl BankDown {
    pub const NAME: &'static str = "experts_bank_down";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `plan` has; none if the numbers make no size.
    pub fn plan_bytes() -> Option<u64> {
        bytes(32, &[whole(5760), whole(4)])
    }

    /// So many bytes `order` has; none if the numbers make no size.
    pub fn order_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(576)])
    }

    /// So many bytes `band` has; none if the numbers make no size.
    pub fn band_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(256)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `pool` has; none if the numbers make no size.
    pub fn pool_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(width), whole(4538368)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 8..=33252)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.plan.takes("plan", Self::plan_bytes(), 16)?;
        self.order.takes("order", Self::order_bytes(self.rows), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
        self.band.takes("band", Self::band_bytes(self.rows), 16)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        range("width", &[self.width], 1..=384)?;
        self.pool.takes("pool", Self::pool_bytes(self.width), 16)?;
        self.selected.map_or(Ok(()), |spot| spot.takes("selected", Self::selected_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::InOut, "plan", self.plan.first(Self::plan_bytes()))),
            Some((Use::In, "order", self.order.first(Self::order_bytes(self.rows)))),
            Some((Use::In, "mid", self.mid.first(Self::mid_bytes(self.rows)))),
            Some((Use::Work, "band", self.band.first(Self::band_bytes(self.rows)))),
            Some((Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots)))),
            Some((Use::In, "pool", self.pool.first(Self::pool_bytes(self.width)))),
            self.selected.map(|spot| (Use::In, "selected", spot.first(Self::selected_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBankDown> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBankDown {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
            plan: ground.address(self.plan)?,
            order: ground.address(self.order)?,
            mid: ground.address(self.mid)?,
            band: ground.address(self.band)?,
            slots: self.slots,
            cache: ground.address(self.cache)?,
            width: self.width,
            pool: ground.address(self.pool)?,
            selected: self.selected.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.bank_down)(&raw, queue) }, of.why)
    }
}

/// The keeper takes over arrivals: up behind the first products, down behind the second ones
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BankKeep {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=1
    pub half: i32,
    /// 8..=33252
    pub rows: i32,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read and written: i32 [384], at a multiple of 4
    pub places: Spot,
    /// read and written: u8 [slots][4538368], at a multiple of 16
    pub cache: Spot,
    /// read and written: u32 [384], at a multiple of 4
    pub history: Spot,
    /// 1..=384
    pub width: i32,
    /// read and written: i32 [2312], at a multiple of 16
    pub table: Spot,
    /// read: u8 [width][4538368], at a multiple of 16
    pub pool: Spot,
    /// read: u32 [384], at a multiple of 4; may be missing
    pub selected: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawBankKeep {
    status: u64,
    half: i32,
    rows: i32,
    ids: u64,
    slots: i32,
    places: u64,
    cache: u64,
    history: u64,
    width: i32,
    table: u64,
    pool: u64,
    selected: u64,
}
const _: () = assert!(size_of::<RawBankKeep>() == 88 && std::mem::offset_of!(RawBankKeep, selected) == 80);

impl BankKeep {
    pub const NAME: &'static str = "experts_bank_keep";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(32, &[whole(2312)])
    }

    /// So many bytes `pool` has; none if the numbers make no size.
    pub fn pool_bytes(width: i32) -> Option<u64> {
        bytes(8, &[whole(width), whole(4538368)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("half", &[self.half], 0..=1)?;
        range("rows", &[self.rows], 8..=33252)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        self.history.takes("history", Self::history_bytes(), 4)?;
        range("width", &[self.width], 1..=384)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.pool.takes("pool", Self::pool_bytes(self.width), 16)?;
        self.selected.map_or(Ok(()), |spot| spot.takes("selected", Self::selected_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::InOut, "places", self.places.first(Self::places_bytes()))),
            Some((Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.slots)))),
            Some((Use::InOut, "history", self.history.first(Self::history_bytes()))),
            Some((Use::InOut, "table", self.table.first(Self::table_bytes()))),
            Some((Use::In, "pool", self.pool.first(Self::pool_bytes(self.width)))),
            self.selected.map(|spot| (Use::In, "selected", spot.first(Self::selected_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBankKeep> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBankKeep {
            status: ground.address(self.status)?,
            half: self.half,
            rows: self.rows,
            ids: ground.address(self.ids)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            cache: ground.address(self.cache)?,
            history: ground.address(self.history)?,
            width: self.width,
            table: ground.address(self.table)?,
            pool: ground.address(self.pool)?,
            selected: self.selected.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.bank_keep)(&raw, queue) }, of.why)
    }
}

/// Add the shared expert to the rounded routes and post the four quarters
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepPost {
    /// 8..=4092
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
    /// read: half [rows][5120], at a multiple of 16
    pub routed: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub shared: Spot,
    /// written: half [up(rows, 4) / 4][5120], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSweepPost {
    rows: i32,
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    routed: u64,
    shared: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSweepPost>() == 72 && std::mem::offset_of!(RawSweepPost, output) == 64);

impl SweepPost {
    pub const NAME: &'static str = "experts_sweep_post";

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

    /// So many bytes `routed` has; none if the numbers make no size.
    pub fn routed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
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
        self.routed.takes("routed", Self::routed_bytes(self.rows), 16)?;
        self.shared.takes("shared", Self::shared_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.stride))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.stride))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.stride))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.stride))),
            (Use::In, "routed", self.routed.first(Self::routed_bytes(self.rows))),
            (Use::In, "shared", self.shared.first(Self::shared_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSweepPost> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSweepPost {
            rows: self.rows,
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            routed: ground.address(self.routed)?,
            shared: ground.address(self.shared)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sweep_post)(&raw, queue) }, of.why)
    }
}

/// Ask the processor for misses while the card computes resident and shared experts
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostSix {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=6
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [384][5120][2], at a multiple of 16
    pub router: Spot,
    /// read: f32 [384], at a multiple of 16
    pub bias: Spot,
    /// read: f32 [6][80][32], at a multiple of 16
    pub sums: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub half: Spot,
    /// written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: u8 [384][1152][2560], at a multiple of 8
    pub up: Spot,
    /// read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh
    pub up_scale: Spot,
    /// read: u8 [384][5120][288], at a multiple of 8
    pub down: Spot,
    /// read: u64 [384][160][32], at a multiple of 8
    pub down_scale: Spot,
    /// read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up, in planes as attention.latent_query has them
    pub codes0: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high0: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [576][2560], at a multiple of 16
    pub codes1: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high1: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale1: Spot,
    /// read: u32 [160][18][32][4], at a multiple of 16. its third matrix
    pub low: Spot,
    /// read: f32 [160][18][32][2], at a multiple of 8. step * 2^130, offset
    pub step: Spot,
    /// read: u32 [160][18][32], at a multiple of 4
    pub top: Spot,
    /// written: f32 [5][6][384], at a multiple of 16. of a fifth of the places each
    pub scores: Spot,
    /// written: f32 [rows][6], at a multiple of 4
    pub weights: Spot,
    /// written: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// written: u32 [37][4], at a multiple of 16. the shared expert, then the chosen ones, ascending; how one is written: six.cu, Job
    pub jobs: Spot,
    /// read and written: u32 [64], at a multiple of 4. zero before and after
    pub work: Spot,
    /// written: half [42][1152], at a multiple of 4. a route's 576 gates, then what they pass on, in the jobs' order; from 36 on the shared expert's rows
    pub middle: Spot,
    /// written: half [rows * 6][5120], at a multiple of 4. not yet weighted
    pub routes: Spot,
    /// written: half [rows][5120], at a multiple of 4
    pub shared: Spot,
    /// 1..=15360. places of the pool that all layers share
    pub slots: i32,
    /// read: i32 [384], at a multiple of 4. -1 selects the original quarter, otherwise a place of the pool
    pub places: Spot,
    /// read: u8 [slots][4538368], at a multiple of 16. a place holds a quarter whole: up codes, up scales, down codes, down scales
    pub cache: Spot,
    /// 0..=39
    pub layer: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u32 [22020096], at a multiple of 16. each card writes its quarter of the rows there, the first one the routes and what its layer chose
    pub mail: Spot,
    /// read: u32 [1], at a multiple of 4. the round's own number
    pub turn: Spot,
    /// read: u8 [12], at a multiple of 16. by the kind of a layer (host.cuh, kind_of): so many quarters of a tile the cards compute for every expert without a place
    pub shares: Spot,
    /// written: u32 [4], at a multiple of 16. for links.host_settle: a bit for each route without a result here, then one for each that the processor is asked
    pub asked: Spot,
}

#[repr(C)]
pub(crate) struct RawHostSix {
    status: u64,
    rows: i32,
    hidden: u64,
    router: u64,
    bias: u64,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
    up: u64,
    up_scale: u64,
    down: u64,
    down_scale: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    low: u64,
    step: u64,
    top: u64,
    scores: u64,
    weights: u64,
    ids: u64,
    jobs: u64,
    work: u64,
    middle: u64,
    routes: u64,
    shared: u64,
    slots: i32,
    places: u64,
    cache: u64,
    layer: i32,
    rank: i32,
    mail: u64,
    turn: u64,
    shares: u64,
    asked: u64,
}
const _: () = assert!(size_of::<RawHostSix>() == 304 && std::mem::offset_of!(RawHostSix, asked) == 296);

impl HostSix {
    pub const NAME: &'static str = "experts_host_six";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(2)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(1152), whole(2560)])
    }

    /// So many bytes `up_scale` has; none if the numbers make no size.
    pub fn up_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(36), whole(8), whole(32)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(288)])
    }

    /// So many bytes `down_scale` has; none if the numbers make no size.
    pub fn down_scale_bytes() -> Option<u64> {
        bytes(64, &[whole(384), whole(160), whole(32)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(4)])
    }

    /// So many bytes `step` has; none if the numbers make no size.
    pub fn step_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(2)])
    }

    /// So many bytes `top` has; none if the numbers make no size.
    pub fn top_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(6), whole(384)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `jobs` has; none if the numbers make no size.
    pub fn jobs_bytes() -> Option<u64> {
        bytes(32, &[whole(37), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(64)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes() -> Option<u64> {
        bytes(16, &[whole(42), whole(1152)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(32, &[whole(22020096)])
    }

    /// So many bytes `turn` has; none if the numbers make no size.
    pub fn turn_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `shares` has; none if the numbers make no size.
    pub fn shares_bytes() -> Option<u64> {
        bytes(8, &[whole(12)])
    }

    /// So many bytes `asked` has; none if the numbers make no size.
    pub fn asked_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=6)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.half.takes("half", Self::half_bytes(), 256)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.up.takes("up", Self::up_bytes(), 8)?;
        self.up_scale.takes("up_scale", Self::up_scale_bytes(), 8)?;
        self.down.takes("down", Self::down_bytes(), 8)?;
        self.down_scale.takes("down_scale", Self::down_scale_bytes(), 8)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.high1.takes("high1", Self::high1_bytes(), 16)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.step.takes("step", Self::step_bytes(), 8)?;
        self.top.takes("top", Self::top_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.jobs.takes("jobs", Self::jobs_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 4)?;
        self.middle.takes("middle", Self::middle_bytes(), 4)?;
        self.routes.takes("routes", Self::routes_bytes(self.rows), 4)?;
        self.shared.takes("shared", Self::shared_bytes(self.rows), 4)?;
        range("slots", &[self.slots], 1..=15360)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        range("layer", &[self.layer], 0..=39)?;
        range("rank", &[self.rank], 0..=3)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.turn.takes("turn", Self::turn_bytes(), 4)?;
        self.shares.takes("shares", Self::shares_bytes(), 16)?;
        self.asked.takes("asked", Self::asked_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "sums", self.sums.first(Self::sums_bytes())),
            (Use::In, "half", self.half.first(Self::half_bytes())),
            (Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::In, "up_scale", self.up_scale.first(Self::up_scale_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes())),
            (Use::In, "down_scale", self.down_scale.first(Self::down_scale_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::In, "codes1", self.codes1.first(Self::codes1_bytes())),
            (Use::In, "high1", self.high1.first(Self::high1_bytes())),
            (Use::In, "scale1", self.scale1.first(Self::scale1_bytes())),
            (Use::In, "low", self.low.first(Self::low_bytes())),
            (Use::In, "step", self.step.first(Self::step_bytes())),
            (Use::In, "top", self.top.first(Self::top_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "jobs", self.jobs.first(Self::jobs_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::Out, "middle", self.middle.first(Self::middle_bytes())),
            (Use::Out, "routes", self.routes.first(Self::routes_bytes(self.rows))),
            (Use::Out, "shared", self.shared.first(Self::shared_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::In, "turn", self.turn.first(Self::turn_bytes())),
            (Use::In, "shares", self.shares.first(Self::shares_bytes())),
            (Use::Out, "asked", self.asked.first(Self::asked_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawHostSix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawHostSix {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            bias: ground.address(self.bias)?,
            sums: ground.address(self.sums)?,
            half: ground.address(self.half)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            up: ground.address(self.up)?,
            up_scale: ground.address(self.up_scale)?,
            down: ground.address(self.down)?,
            down_scale: ground.address(self.down_scale)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            high1: ground.address(self.high1)?,
            scale1: ground.address(self.scale1)?,
            low: ground.address(self.low)?,
            step: ground.address(self.step)?,
            top: ground.address(self.top)?,
            scores: ground.address(self.scores)?,
            weights: ground.address(self.weights)?,
            ids: ground.address(self.ids)?,
            jobs: ground.address(self.jobs)?,
            work: ground.address(self.work)?,
            middle: ground.address(self.middle)?,
            routes: ground.address(self.routes)?,
            shared: ground.address(self.shared)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            cache: ground.address(self.cache)?,
            layer: self.layer,
            rank: self.rank,
            mail: ground.address(self.mail)?,
            turn: ground.address(self.turn)?,
            shares: ground.address(self.shares)?,
            asked: ground.address(self.asked)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.host_six)(&raw, queue) }, of.why)
    }
}

/// Send selected routes to the processor, one outstanding request per board
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostPost {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=4092
    pub rows: i32,
    /// 0..=39
    pub layer: i32,
    /// read and written: u32 [22020096], at a multiple of 16
    pub mail: Spot,
    /// read and written: u32 [386], at a multiple of 4. first 384 flags indexed by expert, last two words reserved through host_sum
    pub selected: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [rows][6], at a multiple of 4
    pub gains: Spot,
}

#[repr(C)]
pub(crate) struct RawHostPost {
    status: u64,
    rows: i32,
    layer: i32,
    mail: u64,
    selected: u64,
    hidden: u64,
    ids: u64,
    gains: u64,
}
const _: () = assert!(size_of::<RawHostPost>() == 56 && std::mem::offset_of!(RawHostPost, gains) == 48);

impl HostPost {
    pub const NAME: &'static str = "experts_host_post";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(32, &[whole(22020096)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(386)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=4092)?;
        range("layer", &[self.layer], 0..=39)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.selected.takes("selected", Self::selected_bytes(), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::InOut, "selected", self.selected.first(Self::selected_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawHostPost> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawHostPost {
            status: ground.address(self.status)?,
            rows: self.rows,
            layer: self.layer,
            mail: ground.address(self.mail)?,
            selected: ground.address(self.selected)?,
            hidden: ground.address(self.hidden)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.host_post)(&raw, queue) }, of.why)
    }
}

/// Collect the weighted four-quarter sum once on the posting rank
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostSum {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=4092
    pub rows: i32,
    /// read and written: u32 [22020096], at a multiple of 16
    pub mail: Spot,
    /// read: u32 [386], at a multiple of 4
    pub selected: Spot,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// 0..=1. 0 for the sum alone, 1 to add into the shared expert
    pub add: i32,
    /// read and written: half [rows][5120], at a multiple of 4
    pub sum: Spot,
}

#[repr(C)]
pub(crate) struct RawHostSum {
    status: u64,
    rows: i32,
    mail: u64,
    selected: u64,
    ids: u64,
    add: i32,
    sum: u64,
}
const _: () = assert!(size_of::<RawHostSum>() == 56 && std::mem::offset_of!(RawHostSum, sum) == 48);

impl HostSum {
    pub const NAME: &'static str = "experts_host_sum";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(32, &[whole(22020096)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes() -> Option<u64> {
        bytes(32, &[whole(386)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `sum` has; none if the numbers make no size.
    pub fn sum_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=4092)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.selected.takes("selected", Self::selected_bytes(), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        range("add", &[self.add], 0..=1)?;
        self.sum.takes("sum", Self::sum_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::In, "selected", self.selected.first(Self::selected_bytes())),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::InOut, "sum", self.sum.first(Self::sum_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawHostSum> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawHostSum {
            status: ground.address(self.status)?,
            rows: self.rows,
            mail: ground.address(self.mail)?,
            selected: ground.address(self.selected)?,
            ids: ground.address(self.ids)?,
            add: self.add,
            sum: ground.address(self.sum)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.host_sum)(&raw, queue) }, of.why)
    }
}

/// Four-part EXL3 experts for a read of 7 to 4,092 rows, writing or adding weighted partial sums
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exl3Read {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 7..=4092
    pub rows: i32,
    /// 1..=384
    pub held: i32,
    /// 1..=536870912
    pub words: i32,
    /// 0..=1. 0: write partial sums, 1: add into existing output (e.g. shared expert)
    pub add: i32,
    /// 8448..=24552. max EXL3 route slots per wave that fit in scratch
    pub slots: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [rows][6], at a multiple of 4
    pub gains: Spot,
    /// read: i32 [384], at a multiple of 16
    pub local: Spot,
    /// read: i32 [held], at a multiple of 16
    pub blocks: Spot,
    /// read: i32 [2][held], at a multiple of 16
    pub bits: Spot,
    /// read: u64 [3][held], at a multiple of 16
    pub off: Spot,
    /// read: half [3][held][5760], at a multiple of 16
    pub scales: Spot,
    /// read: u32 [words], at a multiple of 16
    pub tr: Spot,
    /// work space: u8 [524288 + (min((rows * 6), slots) * 21760)], at a multiple of 16
    pub scratch: Spot,
    /// read and written: half [rows][5120], at a multiple of 8
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawExl3Read {
    status: u64,
    rows: i32,
    held: i32,
    words: i32,
    add: i32,
    slots: i32,
    hidden: u64,
    ids: u64,
    gains: u64,
    local: u64,
    blocks: u64,
    bits: u64,
    off: u64,
    scales: u64,
    tr: u64,
    scratch: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawExl3Read>() == 120 && std::mem::offset_of!(RawExl3Read, output) == 112);

impl Exl3Read {
    pub const NAME: &'static str = "experts_exl3_read";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `local` has; none if the numbers make no size.
    pub fn local_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(held: i32) -> Option<u64> {
        bytes(32, &[whole(held)])
    }

    /// So many bytes `bits` has; none if the numbers make no size.
    pub fn bits_bytes(held: i32) -> Option<u64> {
        bytes(32, &[whole(2), whole(held)])
    }

    /// So many bytes `off` has; none if the numbers make no size.
    pub fn off_bytes(held: i32) -> Option<u64> {
        bytes(64, &[whole(3), whole(held)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(held: i32) -> Option<u64> {
        bytes(16, &[whole(3), whole(held), whole(5760)])
    }

    /// So many bytes `tr` has; none if the numbers make no size.
    pub fn tr_bytes(words: i32) -> Option<u64> {
        bytes(32, &[whole(words)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32, slots: i32) -> Option<u64> {
        bytes(8, &[plus(whole(524288), times(min(times(whole(rows), whole(6)), whole(slots)), whole(21760)))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 7..=4092)?;
        range("held", &[self.held], 1..=384)?;
        range("words", &[self.words], 1..=536870912)?;
        range("add", &[self.add], 0..=1)?;
        range("slots", &[self.slots], 8448..=24552)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.local.takes("local", Self::local_bytes(), 16)?;
        self.blocks.takes("blocks", Self::blocks_bytes(self.held), 16)?;
        self.bits.takes("bits", Self::bits_bytes(self.held), 16)?;
        self.off.takes("off", Self::off_bytes(self.held), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.held), 16)?;
        self.tr.takes("tr", Self::tr_bytes(self.words), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows, self.slots), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::In, "local", self.local.first(Self::local_bytes())),
            (Use::In, "blocks", self.blocks.first(Self::blocks_bytes(self.held))),
            (Use::In, "bits", self.bits.first(Self::bits_bytes(self.held))),
            (Use::In, "off", self.off.first(Self::off_bytes(self.held))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.held))),
            (Use::In, "tr", self.tr.first(Self::tr_bytes(self.words))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows, self.slots))),
            (Use::InOut, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawExl3Read> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawExl3Read {
            status: ground.address(self.status)?,
            rows: self.rows,
            held: self.held,
            words: self.words,
            add: self.add,
            slots: self.slots,
            hidden: ground.address(self.hidden)?,
            ids: ground.address(self.ids)?,
            gains: ground.address(self.gains)?,
            local: ground.address(self.local)?,
            blocks: ground.address(self.blocks)?,
            bits: ground.address(self.bits)?,
            off: ground.address(self.off)?,
            scales: ground.address(self.scales)?,
            tr: ground.address(self.tr)?,
            scratch: ground.address(self.scratch)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.exl3_read)(&raw, queue) }, of.why)
    }
}

/// Read the resident native subset of a mixed layer by directory (EXL3 routes skipped by join)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedRead {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// written: u32 [1153][4], at a multiple of 16
    pub plan: Spot,
    /// written: u16 [rows][6], at a multiple of 16
    pub order: Spot,
    /// written: half [rows * 6][576], at a multiple of 16
    pub mid: Spot,
    /// written: half [rows * 6][5120], at a multiple of 8
    pub output: Spot,
    /// 1..=384
    pub slots: i32,
    /// read: i32 [384], at a multiple of 4. -1: expert lies in EXL3, otherwise slot in cache
    pub places: Spot,
    /// read: u8 [slots][4538368], at a multiple of 16. resident native quarters in words.rs form
    pub cache: Spot,
}

#[repr(C)]
pub(crate) struct RawMixedRead {
    status: u64,
    rows: i32,
    hidden: u64,
    ids: u64,
    plan: u64,
    order: u64,
    mid: u64,
    output: u64,
    slots: i32,
    places: u64,
    cache: u64,
}
const _: () = assert!(size_of::<RawMixedRead>() == 88 && std::mem::offset_of!(RawMixedRead, cache) == 80);

impl MixedRead {
    pub const NAME: &'static str = "experts_mixed_read";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `plan` has; none if the numbers make no size.
    pub fn plan_bytes() -> Option<u64> {
        bytes(32, &[whole(1153), whole(4)])
    }

    /// So many bytes `order` has; none if the numbers make no size.
    pub fn order_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(576)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 7..=4092)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.plan.takes("plan", Self::plan_bytes(), 16)?;
        self.order.takes("order", Self::order_bytes(self.rows), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 8)?;
        range("slots", &[self.slots], 1..=384)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "plan", self.plan.first(Self::plan_bytes())),
            (Use::Out, "order", self.order.first(Self::order_bytes(self.rows))),
            (Use::Out, "mid", self.mid.first(Self::mid_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawMixedRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawMixedRead {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            ids: ground.address(self.ids)?,
            plan: ground.address(self.plan)?,
            order: ground.address(self.order)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            cache: ground.address(self.cache)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.mixed_read)(&raw, queue) }, of.why)
    }
}

/// Six-row router, shared expert, resident native and four-part EXL3 experts in one crew of 160 blocks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrewSix {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=6
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [384][5120][2], at a multiple of 16
    pub router: Spot,
    /// read: f32 [384], at a multiple of 16
    pub bias: Spot,
    /// read: f32 [6][80][32], at a multiple of 16
    pub sums: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub half: Spot,
    /// written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up
    pub codes0: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high0: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [576][2560], at a multiple of 16
    pub codes1: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high1: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale1: Spot,
    /// read: u32 [160][18][32][4], at a multiple of 16. its third matrix
    pub low: Spot,
    /// read: f32 [160][18][32][2], at a multiple of 8
    pub step: Spot,
    /// read: u32 [160][18][32], at a multiple of 4
    pub top: Spot,
    /// written: f32 [5][6][384], at a multiple of 16
    pub scores: Spot,
    /// written: f32 [rows][6], at a multiple of 4
    pub weights: Spot,
    /// written: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// written: u32 [37][4], at a multiple of 16
    pub jobs: Spot,
    /// read and written: u32 [64], at a multiple of 4. zero before and after
    pub work: Spot,
    /// written: half [42][1152], at a multiple of 4
    pub middle: Spot,
    /// written: half [rows * 6][5120], at a multiple of 8. native and EXL3 routes written; missing routes untouched
    pub routes: Spot,
    /// written: half [rows][5120], at a multiple of 4
    pub shared: Spot,
    /// 1..=384. resident native quarters of this layer
    pub slots: i32,
    /// read: i32 [384], at a multiple of 4. -1: expert lies in EXL3, otherwise slot in cache
    pub places: Spot,
    /// read: u8 [slots][4538368], at a multiple of 16. resident native quarters in words.rs form
    pub cache: Spot,
    /// 1..=384. EXL3 experts held on this card
    pub held: i32,
    /// 1..=536870912
    pub words: i32,
    /// read: i32 [384], at a multiple of 16. -1: expert is native, otherwise slot in EXL3 bank
    pub local: Spot,
    /// read: i32 [held], at a multiple of 16
    pub blocks: Spot,
    /// read: i32 [2][held], at a multiple of 16
    pub bits: Spot,
    /// read: u64 [3][held], at a multiple of 16
    pub off: Spot,
    /// read: half [3][held][5760], at a multiple of 16
    pub scales: Spot,
    /// read: u32 [words], at a multiple of 16
    pub tr: Spot,
    /// work space: u8 [2048 + ((rows * 6) * 42240)], at a multiple of 16
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawCrewSix {
    status: u64,
    rows: i32,
    hidden: u64,
    router: u64,
    bias: u64,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    low: u64,
    step: u64,
    top: u64,
    scores: u64,
    weights: u64,
    ids: u64,
    jobs: u64,
    work: u64,
    middle: u64,
    routes: u64,
    shared: u64,
    slots: i32,
    places: u64,
    cache: u64,
    held: i32,
    words: i32,
    local: u64,
    blocks: u64,
    bits: u64,
    off: u64,
    scales: u64,
    tr: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawCrewSix>() == 296 && std::mem::offset_of!(RawCrewSix, scratch) == 288);

impl CrewSix {
    pub const NAME: &'static str = "experts_crew_six";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(2)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(4)])
    }

    /// So many bytes `step` has; none if the numbers make no size.
    pub fn step_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(2)])
    }

    /// So many bytes `top` has; none if the numbers make no size.
    pub fn top_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(6), whole(384)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `jobs` has; none if the numbers make no size.
    pub fn jobs_bytes() -> Option<u64> {
        bytes(32, &[whole(37), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(64)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes() -> Option<u64> {
        bytes(16, &[whole(42), whole(1152)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `local` has; none if the numbers make no size.
    pub fn local_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(held: i32) -> Option<u64> {
        bytes(32, &[whole(held)])
    }

    /// So many bytes `bits` has; none if the numbers make no size.
    pub fn bits_bytes(held: i32) -> Option<u64> {
        bytes(32, &[whole(2), whole(held)])
    }

    /// So many bytes `off` has; none if the numbers make no size.
    pub fn off_bytes(held: i32) -> Option<u64> {
        bytes(64, &[whole(3), whole(held)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(held: i32) -> Option<u64> {
        bytes(16, &[whole(3), whole(held), whole(5760)])
    }

    /// So many bytes `tr` has; none if the numbers make no size.
    pub fn tr_bytes(words: i32) -> Option<u64> {
        bytes(32, &[whole(words)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[plus(whole(2048), times(times(whole(rows), whole(6)), whole(42240)))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=6)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.half.takes("half", Self::half_bytes(), 256)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.high1.takes("high1", Self::high1_bytes(), 16)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.step.takes("step", Self::step_bytes(), 8)?;
        self.top.takes("top", Self::top_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.jobs.takes("jobs", Self::jobs_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 4)?;
        self.middle.takes("middle", Self::middle_bytes(), 4)?;
        self.routes.takes("routes", Self::routes_bytes(self.rows), 8)?;
        self.shared.takes("shared", Self::shared_bytes(self.rows), 4)?;
        range("slots", &[self.slots], 1..=384)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        range("held", &[self.held], 1..=384)?;
        range("words", &[self.words], 1..=536870912)?;
        self.local.takes("local", Self::local_bytes(), 16)?;
        self.blocks.takes("blocks", Self::blocks_bytes(self.held), 16)?;
        self.bits.takes("bits", Self::bits_bytes(self.held), 16)?;
        self.off.takes("off", Self::off_bytes(self.held), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.held), 16)?;
        self.tr.takes("tr", Self::tr_bytes(self.words), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "sums", self.sums.first(Self::sums_bytes())),
            (Use::In, "half", self.half.first(Self::half_bytes())),
            (Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::In, "codes1", self.codes1.first(Self::codes1_bytes())),
            (Use::In, "high1", self.high1.first(Self::high1_bytes())),
            (Use::In, "scale1", self.scale1.first(Self::scale1_bytes())),
            (Use::In, "low", self.low.first(Self::low_bytes())),
            (Use::In, "step", self.step.first(Self::step_bytes())),
            (Use::In, "top", self.top.first(Self::top_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "jobs", self.jobs.first(Self::jobs_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::Out, "middle", self.middle.first(Self::middle_bytes())),
            (Use::Out, "routes", self.routes.first(Self::routes_bytes(self.rows))),
            (Use::Out, "shared", self.shared.first(Self::shared_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::In, "local", self.local.first(Self::local_bytes())),
            (Use::In, "blocks", self.blocks.first(Self::blocks_bytes(self.held))),
            (Use::In, "bits", self.bits.first(Self::bits_bytes(self.held))),
            (Use::In, "off", self.off.first(Self::off_bytes(self.held))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.held))),
            (Use::In, "tr", self.tr.first(Self::tr_bytes(self.words))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawCrewSix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawCrewSix {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            bias: ground.address(self.bias)?,
            sums: ground.address(self.sums)?,
            half: ground.address(self.half)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            high1: ground.address(self.high1)?,
            scale1: ground.address(self.scale1)?,
            low: ground.address(self.low)?,
            step: ground.address(self.step)?,
            top: ground.address(self.top)?,
            scores: ground.address(self.scores)?,
            weights: ground.address(self.weights)?,
            ids: ground.address(self.ids)?,
            jobs: ground.address(self.jobs)?,
            work: ground.address(self.work)?,
            middle: ground.address(self.middle)?,
            routes: ground.address(self.routes)?,
            shared: ground.address(self.shared)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            cache: ground.address(self.cache)?,
            held: self.held,
            words: self.words,
            local: ground.address(self.local)?,
            blocks: ground.address(self.blocks)?,
            bits: ground.address(self.bits)?,
            off: ground.address(self.off)?,
            scales: ground.address(self.scales)?,
            tr: ground.address(self.tr)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.crew_six)(&raw, queue) }, of.why)
    }
}

/// Eight-row router, shared expert, resident native and four-part EXL3 experts in one crew of 160 blocks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrewEight {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [384][5120][2], at a multiple of 16
    pub router: Spot,
    /// read: f32 [384], at a multiple of 16
    pub bias: Spot,
    /// read: f32 [8][80][32], at a multiple of 16
    pub sums: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub half: Spot,
    /// written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up
    pub codes0: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high0: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [576][2560], at a multiple of 16
    pub codes1: Spot,
    /// read: u32 [576][160], at a multiple of 16
    pub high1: Spot,
    /// read: half [576][160][2], at a multiple of 16
    pub scale1: Spot,
    /// read: u32 [160][18][32][4], at a multiple of 16. its third matrix
    pub low: Spot,
    /// read: f32 [160][18][32][2], at a multiple of 8
    pub step: Spot,
    /// read: u32 [160][18][32], at a multiple of 4
    pub top: Spot,
    /// written: f32 [5][8][384], at a multiple of 16
    pub scores: Spot,
    /// written: f32 [rows][6], at a multiple of 4
    pub weights: Spot,
    /// written: i32 [rows][6], at a multiple of 4
    pub ids: Spot,
    /// written: u32 [49][4], at a multiple of 16
    pub jobs: Spot,
    /// read and written: u32 [64], at a multiple of 4. zero before and after
    pub work: Spot,
    /// written: half [56][1152], at a multiple of 4
    pub middle: Spot,
    /// written: half [rows * 6][5120], at a multiple of 8. native and EXL3 routes written; missing routes untouched
    pub routes: Spot,
    /// written: half [rows][5120], at a multiple of 4
    pub shared: Spot,
    /// 1..=384. resident native quarters of this layer
    pub slots: i32,
    /// read: i32 [384], at a multiple of 4. -1: expert lies in EXL3, otherwise slot in cache
    pub places: Spot,
    /// read: u8 [slots][4538368], at a multiple of 16. resident native quarters in words.rs form
    pub cache: Spot,
    /// 1..=384. EXL3 experts held on this card
    pub held: i32,
    /// 1..=536870912
    pub words: i32,
    /// read: i32 [384], at a multiple of 16. -1: expert is native, otherwise slot in EXL3 bank
    pub local: Spot,
    /// read: i32 [held], at a multiple of 16
    pub blocks: Spot,
    /// read: i32 [2][held], at a multiple of 16
    pub bits: Spot,
    /// read: u64 [3][held], at a multiple of 16
    pub off: Spot,
    /// read: half [3][held][5760], at a multiple of 16
    pub scales: Spot,
    /// read: u32 [words], at a multiple of 16
    pub tr: Spot,
    /// work space: u8 [2048 + ((rows * 6) * 42240)], at a multiple of 16
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawCrewEight {
    status: u64,
    rows: i32,
    hidden: u64,
    router: u64,
    bias: u64,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    low: u64,
    step: u64,
    top: u64,
    scores: u64,
    weights: u64,
    ids: u64,
    jobs: u64,
    work: u64,
    middle: u64,
    routes: u64,
    shared: u64,
    slots: i32,
    places: u64,
    cache: u64,
    held: i32,
    words: i32,
    local: u64,
    blocks: u64,
    bits: u64,
    off: u64,
    scales: u64,
    tr: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawCrewEight>() == 296 && std::mem::offset_of!(RawCrewEight, scratch) == 288);

impl CrewEight {
    pub const NAME: &'static str = "experts_crew_eight";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(8, &[whole(384), whole(5120), whole(2)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(576), whole(2560)])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes() -> Option<u64> {
        bytes(32, &[whole(576), whole(160)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(576), whole(160), whole(2)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(4)])
    }

    /// So many bytes `step` has; none if the numbers make no size.
    pub fn step_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32), whole(2)])
    }

    /// So many bytes `top` has; none if the numbers make no size.
    pub fn top_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(18), whole(32)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(8), whole(384)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6)])
    }

    /// So many bytes `jobs` has; none if the numbers make no size.
    pub fn jobs_bytes() -> Option<u64> {
        bytes(32, &[whole(49), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(64)])
    }

    /// So many bytes `middle` has; none if the numbers make no size.
    pub fn middle_bytes() -> Option<u64> {
        bytes(16, &[whole(56), whole(1152)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(6)), whole(5120)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(4538368)])
    }

    /// So many bytes `local` has; none if the numbers make no size.
    pub fn local_bytes() -> Option<u64> {
        bytes(32, &[whole(384)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(held: i32) -> Option<u64> {
        bytes(32, &[whole(held)])
    }

    /// So many bytes `bits` has; none if the numbers make no size.
    pub fn bits_bytes(held: i32) -> Option<u64> {
        bytes(32, &[whole(2), whole(held)])
    }

    /// So many bytes `off` has; none if the numbers make no size.
    pub fn off_bytes(held: i32) -> Option<u64> {
        bytes(64, &[whole(3), whole(held)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(held: i32) -> Option<u64> {
        bytes(16, &[whole(3), whole(held), whole(5760)])
    }

    /// So many bytes `tr` has; none if the numbers make no size.
    pub fn tr_bytes(words: i32) -> Option<u64> {
        bytes(32, &[whole(words)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[plus(whole(2048), times(times(whole(rows), whole(6)), whole(42240)))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.half.takes("half", Self::half_bytes(), 256)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.high1.takes("high1", Self::high1_bytes(), 16)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.step.takes("step", Self::step_bytes(), 8)?;
        self.top.takes("top", Self::top_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.jobs.takes("jobs", Self::jobs_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 4)?;
        self.middle.takes("middle", Self::middle_bytes(), 4)?;
        self.routes.takes("routes", Self::routes_bytes(self.rows), 8)?;
        self.shared.takes("shared", Self::shared_bytes(self.rows), 4)?;
        range("slots", &[self.slots], 1..=384)?;
        self.places.takes("places", Self::places_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        range("held", &[self.held], 1..=384)?;
        range("words", &[self.words], 1..=536870912)?;
        self.local.takes("local", Self::local_bytes(), 16)?;
        self.blocks.takes("blocks", Self::blocks_bytes(self.held), 16)?;
        self.bits.takes("bits", Self::bits_bytes(self.held), 16)?;
        self.off.takes("off", Self::off_bytes(self.held), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.held), 16)?;
        self.tr.takes("tr", Self::tr_bytes(self.words), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "router", self.router.first(Self::router_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "sums", self.sums.first(Self::sums_bytes())),
            (Use::In, "half", self.half.first(Self::half_bytes())),
            (Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::In, "codes1", self.codes1.first(Self::codes1_bytes())),
            (Use::In, "high1", self.high1.first(Self::high1_bytes())),
            (Use::In, "scale1", self.scale1.first(Self::scale1_bytes())),
            (Use::In, "low", self.low.first(Self::low_bytes())),
            (Use::In, "step", self.step.first(Self::step_bytes())),
            (Use::In, "top", self.top.first(Self::top_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::Out, "jobs", self.jobs.first(Self::jobs_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::Out, "middle", self.middle.first(Self::middle_bytes())),
            (Use::Out, "routes", self.routes.first(Self::routes_bytes(self.rows))),
            (Use::Out, "shared", self.shared.first(Self::shared_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::In, "local", self.local.first(Self::local_bytes())),
            (Use::In, "blocks", self.blocks.first(Self::blocks_bytes(self.held))),
            (Use::In, "bits", self.bits.first(Self::bits_bytes(self.held))),
            (Use::In, "off", self.off.first(Self::off_bytes(self.held))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.held))),
            (Use::In, "tr", self.tr.first(Self::tr_bytes(self.words))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawCrewEight> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawCrewEight {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            router: ground.address(self.router)?,
            bias: ground.address(self.bias)?,
            sums: ground.address(self.sums)?,
            half: ground.address(self.half)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            high1: ground.address(self.high1)?,
            scale1: ground.address(self.scale1)?,
            low: ground.address(self.low)?,
            step: ground.address(self.step)?,
            top: ground.address(self.top)?,
            scores: ground.address(self.scores)?,
            weights: ground.address(self.weights)?,
            ids: ground.address(self.ids)?,
            jobs: ground.address(self.jobs)?,
            work: ground.address(self.work)?,
            middle: ground.address(self.middle)?,
            routes: ground.address(self.routes)?,
            shared: ground.address(self.shared)?,
            slots: self.slots,
            places: ground.address(self.places)?,
            cache: ground.address(self.cache)?,
            held: self.held,
            words: self.words,
            local: ground.address(self.local)?,
            blocks: ground.address(self.blocks)?,
            bits: ground.address(self.bits)?,
            off: ground.address(self.off)?,
            scales: ground.address(self.scales)?,
            tr: ground.address(self.tr)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &Experts, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.crew_eight)(&raw, queue) }, of.why)
    }
}
