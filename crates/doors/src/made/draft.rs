// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/draft/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Draft {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    tap: unsafe extern "C" fn(*const RawTap, Handle) -> i32,
    follow: unsafe extern "C" fn(*const RawFollow, Handle) -> i32,
    shift: unsafe extern "C" fn(*const RawShift, Handle) -> i32,
    features: unsafe extern "C" fn(*const RawFeatures, Handle) -> i32,
    remember: unsafe extern "C" fn(*const RawRemember, Handle) -> i32,
    begin: unsafe extern "C" fn(*const RawBegin, Handle) -> i32,
    shift_eight: unsafe extern "C" fn(*const RawShiftEight, Handle) -> i32,
    project: unsafe extern "C" fn(*const RawProject, Handle) -> i32,
    filter: unsafe extern "C" fn(*const RawFilter, Handle) -> i32,
    join: unsafe extern "C" fn(*const RawJoin, Handle) -> i32,
    product: unsafe extern "C" fn(*const RawProduct, Handle) -> i32,
    turn: unsafe extern "C" fn(*const RawTurn, Handle) -> i32,
    look: unsafe extern "C" fn(*const RawLook, Handle) -> i32,
    collect: unsafe extern "C" fn(*const RawCollect, Handle) -> i32,
    masks: unsafe extern "C" fn(*const RawMasks, Handle) -> i32,
    lists: unsafe extern "C" fn(*const RawLists, Handle) -> i32,
    rank: unsafe extern "C" fn(*const RawRank, Handle) -> i32,
    edges: unsafe extern "C" fn(*const RawEdges, Handle) -> i32,
    propose: unsafe extern "C" fn(*const RawPropose, Handle) -> i32,
    sized_tap: unsafe extern "C" fn(*const RawSizedTap, Handle) -> i32,
    sized_tap_ten: unsafe extern "C" fn(*const RawSizedTapTen, Handle) -> i32,
    half_features: unsafe extern "C" fn(*const RawHalfFeatures, Handle) -> i32,
    half_features_ten: unsafe extern "C" fn(*const RawHalfFeaturesTen, Handle) -> i32,
    sized_filter: unsafe extern "C" fn(*const RawSizedFilter, Handle) -> i32,
    sized_turn: unsafe extern "C" fn(*const RawSizedTurn, Handle) -> i32,
    sized_lists: unsafe extern "C" fn(*const RawSizedLists, Handle) -> i32,
    sized_rank: unsafe extern "C" fn(*const RawSizedRank, Handle) -> i32,
    sized_edges: unsafe extern "C" fn(*const RawSizedEdges, Handle) -> i32,
    pair: unsafe extern "C" fn(*const RawPair, Handle) -> i32,
    prior: unsafe extern "C" fn(*const RawPrior, Handle) -> i32,
    branch: unsafe extern "C" fn(*const RawBranch, Handle) -> i32,
    residual: unsafe extern "C" fn(*const RawResidual, Handle) -> i32,
    spark_verify: unsafe extern "C" fn(*const RawSparkVerify, Handle) -> i32,
    spark_verify_four: unsafe extern "C" fn(*const RawSparkVerifyFour, Handle) -> i32,
    spark_attend: unsafe extern "C" fn(*const RawSparkAttend, Handle) -> i32,
    spark_attend_many: unsafe extern "C" fn(*const RawSparkAttendMany, Handle) -> i32,
    spark_context: unsafe extern "C" fn(*const RawSparkContext, Handle) -> i32,
    spark_context_many: unsafe extern "C" fn(*const RawSparkContextMany, Handle) -> i32,
    spark_head: unsafe extern "C" fn(*const RawSparkHead, Handle) -> i32,
    spark_chain: unsafe extern "C" fn(*const RawSparkChain, Handle) -> i32,
    spark_chain_four: unsafe extern "C" fn(*const RawSparkChainFour, Handle) -> i32,
    spark_chain_four_many: unsafe extern "C" fn(*const RawSparkChainFourMany, Handle) -> i32,
    spark_draw: unsafe extern "C" fn(*const RawSparkDraw, Handle) -> i32,
    spark_weigh: unsafe extern "C" fn(*const RawSparkWeigh, Handle) -> i32,
    spark_last: unsafe extern "C" fn(*const RawSparkLast, Handle) -> i32,
    spark_draw_four: unsafe extern "C" fn(*const RawSparkDrawFour, Handle) -> i32,
    spark_weigh_four: unsafe extern "C" fn(*const RawSparkWeighFour, Handle) -> i32,
    spark_last_four: unsafe extern "C" fn(*const RawSparkLastFour, Handle) -> i32,
    spark_open: unsafe extern "C" fn(*const RawSparkOpen, Handle) -> i32,
    spark_open_many: unsafe extern "C" fn(*const RawSparkOpenMany, Handle) -> i32,
    spark_up: unsafe extern "C" fn(*const RawSparkUp, Handle) -> i32,
    spark_up_many: unsafe extern "C" fn(*const RawSparkUpMany, Handle) -> i32,
    spark_down: unsafe extern "C" fn(*const RawSparkDown, Handle) -> i32,
    spark_down_many: unsafe extern "C" fn(*const RawSparkDownMany, Handle) -> i32,
    spark_settle: unsafe extern "C" fn(*const RawSparkSettle, Handle) -> i32,
    spark_settle_many: unsafe extern "C" fn(*const RawSparkSettleMany, Handle) -> i32,
    verify: unsafe extern "C" fn(*const RawVerify, Handle) -> i32,
    context: unsafe extern "C" fn(*const RawContext, Handle) -> i32,
    markov: unsafe extern "C" fn(*const RawMarkov, Handle) -> i32,
    qwen_head: unsafe extern "C" fn(*const RawQwenHead, Handle) -> i32,
    qwen_history: unsafe extern "C" fn(*const RawQwenHistory, Handle) -> i32,
    dense_seed: unsafe extern "C" fn(*const RawDenseSeed, Handle) -> i32,
    dense_join: unsafe extern "C" fn(*const RawDenseJoin, Handle) -> i32,
    dense_keep: unsafe extern "C" fn(*const RawDenseKeep, Handle) -> i32,
    dense_keep_four: unsafe extern "C" fn(*const RawDenseKeepFour, Handle) -> i32,
    causal: unsafe extern "C" fn(*const RawCausal, Handle) -> i32,
    qwen_past: unsafe extern "C" fn(*const RawQwenPast, Handle) -> i32,
    qwen_past_one: unsafe extern "C" fn(*const RawQwenPastOne, Handle) -> i32,
    qwen_past_ten: unsafe extern "C" fn(*const RawQwenPastTen, Handle) -> i32,
    qwen_past_ten_one: unsafe extern "C" fn(*const RawQwenPastTenOne, Handle) -> i32,
    qwen_block: unsafe extern "C" fn(*const RawQwenBlock, Handle) -> i32,
    qwen_block_one: unsafe extern "C" fn(*const RawQwenBlockOne, Handle) -> i32,
    qwen_block_four: unsafe extern "C" fn(*const RawQwenBlockFour, Handle) -> i32,
    qwen_block_four_one: unsafe extern "C" fn(*const RawQwenBlockFourOne, Handle) -> i32,
    qwen_rings: unsafe extern "C" fn(*const RawQwenRings, Handle) -> i32,
    chain: unsafe extern "C" fn(*const RawChain, Handle) -> i32,
    spark_stamp: unsafe extern "C" fn(*const RawSparkStamp, Handle) -> i32,
    spark_confirm: unsafe extern "C" fn(*const RawSparkConfirm, Handle) -> i32,
    spark_confirm_wide: unsafe extern "C" fn(*const RawSparkConfirmWide, Handle) -> i32,
    spark_flat: unsafe extern "C" fn(*const RawSparkFlat, Handle) -> i32,
    spark_note: unsafe extern "C" fn(*const RawSparkNote, Handle) -> i32,
    spark_logits: unsafe extern "C" fn(*const RawSparkLogits, Handle) -> i32,
    spark_panel: unsafe extern "C" fn(*const RawSparkPanel, Handle) -> i32,
    spark_scan: unsafe extern "C" fn(*const RawSparkScan, Handle) -> i32,
    spark_sift: unsafe extern "C" fn(*const RawSparkSift, Handle) -> i32,
    spark_flat_head: unsafe extern "C" fn(*const RawSparkFlatHead, Handle) -> i32,
    spark_flat_head_multi: unsafe extern "C" fn(*const RawSparkFlatHeadMulti, Handle) -> i32,
    spark_scan_many: unsafe extern "C" fn(*const RawSparkScanMany, Handle) -> i32,
    spark_chain_head_multi: unsafe extern "C" fn(*const RawSparkChainHeadMulti, Handle) -> i32,
    spark_sift_confirm: unsafe extern "C" fn(*const RawSparkSiftConfirm, Handle) -> i32,
    spark_sift_confirm_many: unsafe extern "C" fn(*const RawSparkSiftConfirmMany, Handle) -> i32,
    nano_keys: unsafe extern "C" fn(*const RawNanoKeys, Handle) -> i32,
    nano_search: unsafe extern "C" fn(*const RawNanoSearch, Handle) -> i32,
    qwen_screen: unsafe extern "C" fn(*const RawQwenScreen, Handle) -> i32,
    qwen_join: unsafe extern "C" fn(*const RawQwenJoin, Handle) -> i32,
    qwen_pick: unsafe extern "C" fn(*const RawQwenPick, Handle) -> i32,
    qwen_pick_one: unsafe extern "C" fn(*const RawQwenPickOne, Handle) -> i32,
    begin_half: unsafe extern "C" fn(*const RawBeginHalf, Handle) -> i32,
}

impl Draft {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "draft")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("draft", library.entry::<unsafe extern "C" fn() -> u64>("draft_doors")?(), 0xc981a33fa3bf18ec)?;
            Ok(Self {
                why: library.entry("draft_why")?,
                ready: library.entry("draft_open")?,
                tap: library.entry("draft_tap")?,
                follow: library.entry("draft_follow")?,
                shift: library.entry("draft_shift")?,
                features: library.entry("draft_features")?,
                remember: library.entry("draft_remember")?,
                begin: library.entry("draft_begin")?,
                shift_eight: library.entry("draft_shift_eight")?,
                project: library.entry("draft_project")?,
                filter: library.entry("draft_filter")?,
                join: library.entry("draft_join")?,
                product: library.entry("draft_product")?,
                turn: library.entry("draft_turn")?,
                look: library.entry("draft_look")?,
                collect: library.entry("draft_collect")?,
                masks: library.entry("draft_masks")?,
                lists: library.entry("draft_lists")?,
                rank: library.entry("draft_rank")?,
                edges: library.entry("draft_edges")?,
                propose: library.entry("draft_propose")?,
                sized_tap: library.entry("draft_sized_tap")?,
                sized_tap_ten: library.entry("draft_sized_tap_ten")?,
                half_features: library.entry("draft_half_features")?,
                half_features_ten: library.entry("draft_half_features_ten")?,
                sized_filter: library.entry("draft_sized_filter")?,
                sized_turn: library.entry("draft_sized_turn")?,
                sized_lists: library.entry("draft_sized_lists")?,
                sized_rank: library.entry("draft_sized_rank")?,
                sized_edges: library.entry("draft_sized_edges")?,
                pair: library.entry("draft_pair")?,
                prior: library.entry("draft_prior")?,
                branch: library.entry("draft_branch")?,
                residual: library.entry("draft_residual")?,
                spark_verify: library.entry("draft_spark_verify")?,
                spark_verify_four: library.entry("draft_spark_verify_four")?,
                spark_attend: library.entry("draft_spark_attend")?,
                spark_attend_many: library.entry("draft_spark_attend_many")?,
                spark_context: library.entry("draft_spark_context")?,
                spark_context_many: library.entry("draft_spark_context_many")?,
                spark_head: library.entry("draft_spark_head")?,
                spark_chain: library.entry("draft_spark_chain")?,
                spark_chain_four: library.entry("draft_spark_chain_four")?,
                spark_chain_four_many: library.entry("draft_spark_chain_four_many")?,
                spark_draw: library.entry("draft_spark_draw")?,
                spark_weigh: library.entry("draft_spark_weigh")?,
                spark_last: library.entry("draft_spark_last")?,
                spark_draw_four: library.entry("draft_spark_draw_four")?,
                spark_weigh_four: library.entry("draft_spark_weigh_four")?,
                spark_last_four: library.entry("draft_spark_last_four")?,
                spark_open: library.entry("draft_spark_open")?,
                spark_open_many: library.entry("draft_spark_open_many")?,
                spark_up: library.entry("draft_spark_up")?,
                spark_up_many: library.entry("draft_spark_up_many")?,
                spark_down: library.entry("draft_spark_down")?,
                spark_down_many: library.entry("draft_spark_down_many")?,
                spark_settle: library.entry("draft_spark_settle")?,
                spark_settle_many: library.entry("draft_spark_settle_many")?,
                verify: library.entry("draft_verify")?,
                context: library.entry("draft_context")?,
                markov: library.entry("draft_markov")?,
                qwen_head: library.entry("draft_qwen_head")?,
                qwen_history: library.entry("draft_qwen_history")?,
                dense_seed: library.entry("draft_dense_seed")?,
                dense_join: library.entry("draft_dense_join")?,
                dense_keep: library.entry("draft_dense_keep")?,
                dense_keep_four: library.entry("draft_dense_keep_four")?,
                causal: library.entry("draft_causal")?,
                qwen_past: library.entry("draft_qwen_past")?,
                qwen_past_one: library.entry("draft_qwen_past_one")?,
                qwen_past_ten: library.entry("draft_qwen_past_ten")?,
                qwen_past_ten_one: library.entry("draft_qwen_past_ten_one")?,
                qwen_block: library.entry("draft_qwen_block")?,
                qwen_block_one: library.entry("draft_qwen_block_one")?,
                qwen_block_four: library.entry("draft_qwen_block_four")?,
                qwen_block_four_one: library.entry("draft_qwen_block_four_one")?,
                qwen_rings: library.entry("draft_qwen_rings")?,
                chain: library.entry("draft_chain")?,
                spark_stamp: library.entry("draft_spark_stamp")?,
                spark_confirm: library.entry("draft_spark_confirm")?,
                spark_confirm_wide: library.entry("draft_spark_confirm_wide")?,
                spark_flat: library.entry("draft_spark_flat")?,
                spark_note: library.entry("draft_spark_note")?,
                spark_logits: library.entry("draft_spark_logits")?,
                spark_panel: library.entry("draft_spark_panel")?,
                spark_scan: library.entry("draft_spark_scan")?,
                spark_sift: library.entry("draft_spark_sift")?,
                spark_flat_head: library.entry("draft_spark_flat_head")?,
                spark_flat_head_multi: library.entry("draft_spark_flat_head_multi")?,
                spark_scan_many: library.entry("draft_spark_scan_many")?,
                spark_chain_head_multi: library.entry("draft_spark_chain_head_multi")?,
                spark_sift_confirm: library.entry("draft_spark_sift_confirm")?,
                spark_sift_confirm_many: library.entry("draft_spark_sift_confirm_many")?,
                nano_keys: library.entry("draft_nano_keys")?,
                nano_search: library.entry("draft_nano_search")?,
                qwen_screen: library.entry("draft_qwen_screen")?,
                qwen_join: library.entry("draft_qwen_join")?,
                qwen_pick: library.entry("draft_qwen_pick")?,
                qwen_pick_one: library.entry("draft_qwen_pick_one")?,
                begin_half: library.entry("draft_begin_half")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("draft_open", (self.ready)(queue), self.why) }
    }
}

/// Put one target residual in its columns of the fc input
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tap {
    /// 1..=8192
    pub rows: i32,
    /// 0..=4
    pub tap: i32,
    /// read: half [rows][6656], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][5][6656], at a multiple of 16. writes only [row][tap], all five calls precede fc
    pub taps: Spot,
}

#[repr(C)]
pub(crate) struct RawTap {
    rows: i32,
    tap: i32,
    input: u64,
    taps: u64,
}
const _: () = assert!(size_of::<RawTap>() == 24 && std::mem::offset_of!(RawTap, taps) == 16);

impl Tap {
    pub const NAME: &'static str = "draft_tap";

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
        range("rows", &[self.rows], 1..=8192)?;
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
            rows: self.rows,
            tap: self.tap,
            input: ground.address(self.input)?,
            taps: ground.address(self.taps)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.tap)(&raw, queue) }, of.why)
    }
}

/// Follow the target draws in each tree, gathering physical sources before any page moves
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Follow {
    /// 1..=64
    pub rows: i32,
    /// 1..=64
    pub chats: i32,
    /// 1..=64
    pub picks: i32,
    /// read: i32 [chats][5], at a multiple of 4. first row, rows to check (0 for a prompt), first draw, first possible anchor position, table line
    pub requests: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub word: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub family: Spot,
    /// read: i32 [picks], at a multiple of 4
    pub best: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub common: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub window: Spot,
    /// written: i32 [rows], at a multiple of 4. source for every destination row, -1 to skip
    pub path: Spot,
    /// written: i32 [rows], at a multiple of 4. destination is common, unused pairs are identity moves
    pub from_common: Spot,
    /// written: i32 [rows], at a multiple of 4
    pub from_window: Spot,
    /// written: i32 [chats], at a multiple of 4
    pub anchor: Spot,
    /// written: i32 [chats], at a multiple of 4. accepted words behind the root
    pub extra: Spot,
}

#[repr(C)]
pub(crate) struct RawFollow {
    rows: i32,
    chats: i32,
    picks: i32,
    requests: u64,
    word: u64,
    family: u64,
    best: u64,
    common: u64,
    window: u64,
    path: u64,
    from_common: u64,
    from_window: u64,
    anchor: u64,
    extra: u64,
}
const _: () = assert!(size_of::<RawFollow>() == 104 && std::mem::offset_of!(RawFollow, extra) == 96);

impl Follow {
    pub const NAME: &'static str = "draft_follow";

    /// So many bytes `requests` has; none if the numbers make no size.
    pub fn requests_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(5)])
    }

    /// So many bytes `word` has; none if the numbers make no size.
    pub fn word_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `family` has; none if the numbers make no size.
    pub fn family_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(picks: i32) -> Option<u64> {
        bytes(32, &[whole(picks)])
    }

    /// So many bytes `common` has; none if the numbers make no size.
    pub fn common_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `window` has; none if the numbers make no size.
    pub fn window_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `path` has; none if the numbers make no size.
    pub fn path_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `from_common` has; none if the numbers make no size.
    pub fn from_common_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `from_window` has; none if the numbers make no size.
    pub fn from_window_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `extra` has; none if the numbers make no size.
    pub fn extra_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("chats", &[self.chats], 1..=64)?;
        range("picks", &[self.picks], 1..=64)?;
        self.requests.takes("requests", Self::requests_bytes(self.chats), 4)?;
        self.word.takes("word", Self::word_bytes(self.rows), 4)?;
        self.family.takes("family", Self::family_bytes(self.rows), 4)?;
        self.best.takes("best", Self::best_bytes(self.picks), 4)?;
        self.common.takes("common", Self::common_bytes(self.rows), 4)?;
        self.window.takes("window", Self::window_bytes(self.rows), 4)?;
        self.path.takes("path", Self::path_bytes(self.rows), 4)?;
        self.from_common.takes("from_common", Self::from_common_bytes(self.rows), 4)?;
        self.from_window.takes("from_window", Self::from_window_bytes(self.rows), 4)?;
        self.anchor.takes("anchor", Self::anchor_bytes(self.chats), 4)?;
        self.extra.takes("extra", Self::extra_bytes(self.chats), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "requests", self.requests.first(Self::requests_bytes(self.chats))),
            (Use::In, "word", self.word.first(Self::word_bytes(self.rows))),
            (Use::In, "family", self.family.first(Self::family_bytes(self.rows))),
            (Use::In, "best", self.best.first(Self::best_bytes(self.picks))),
            (Use::In, "common", self.common.first(Self::common_bytes(self.rows))),
            (Use::In, "window", self.window.first(Self::window_bytes(self.rows))),
            (Use::Out, "path", self.path.first(Self::path_bytes(self.rows))),
            (Use::Out, "from_common", self.from_common.first(Self::from_common_bytes(self.rows))),
            (Use::Out, "from_window", self.from_window.first(Self::from_window_bytes(self.rows))),
            (Use::Out, "anchor", self.anchor.first(Self::anchor_bytes(self.chats))),
            (Use::Out, "extra", self.extra.first(Self::extra_bytes(self.chats))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFollow> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFollow {
            rows: self.rows,
            chats: self.chats,
            picks: self.picks,
            requests: ground.address(self.requests)?,
            word: ground.address(self.word)?,
            family: ground.address(self.family)?,
            best: ground.address(self.best)?,
            common: ground.address(self.common)?,
            window: ground.address(self.window)?,
            path: ground.address(self.path)?,
            from_common: ground.address(self.from_common)?,
            from_window: ground.address(self.from_window)?,
            anchor: ground.address(self.anchor)?,
            extra: ground.address(self.extra)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.follow)(&raw, queue) }, of.why)
    }
}

/// Gather accepted target rows before overwriting overlapping destinations, across one whole pool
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
    /// read and written: half [2][layers][slots][2][128], at a multiple of 16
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
    pub const NAME: &'static str = "draft_shift";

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
        bytes(16, &[whole(2), whole(layers), whole(slots), whole(2), whole(128)])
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

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.shift)(&raw, queue) }, of.why)
    }
}

/// Multiply the five adjacent target taps by the 33,280-wide fc matrix
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Features {
    /// 1..=8192
    pub rows: i32,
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
    rows: i32,
    scale: f32,
    taps: u64,
    codes: u64,
    scales: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFeatures>() == 40 && std::mem::offset_of!(RawFeatures, output) == 32);

impl Features {
    pub const NAME: &'static str = "draft_features";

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
        range("rows", &[self.rows], 1..=8192)?;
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
            rows: self.rows,
            scale: self.scale,
            taps: ground.address(self.taps)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.features)(&raw, queue) }, of.why)
    }
}

/// Normalize and rotate confirmed context keys. An absent path means every row in order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Remember {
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
    /// read: half [rows][8][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][8][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [slots][8][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][8][128], at a multiple of 16
    pub values: Spot,
}

#[repr(C)]
pub(crate) struct RawRemember {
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
const _: () = assert!(size_of::<RawRemember>() == 72 && std::mem::offset_of!(RawRemember, values) == 64);

impl Remember {
    pub const NAME: &'static str = "draft_remember";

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
    pub fn k_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8192)?;
        range("slots", &[self.slots], 16..=134217728)?;
        self.path.map_or(Ok(()), |spot| spot.takes("path", Self::path_bytes(self.rows), 4))?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.path.map(|spot| (Use::In, "path", spot.first(Self::path_bytes(self.rows)))),
            Some((Use::In, "places", self.places.first(Self::places_bytes(self.rows)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes()))),
            Some((Use::In, "k", self.k.first(Self::k_bytes(self.rows)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.rows)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.slots)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRemember> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRemember {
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

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.remember)(&raw, queue) }, of.why)
    }
}

/// Raw NVFP4 embedding of anchors and masks, float residual and first RMS
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Begin {
    /// 1..=16
    pub chats: i32,
    /// 2..=16
    pub block: i32,
    pub scale: f32,
    /// read: i32 [chats], at a multiple of 4
    pub anchor: Spot,
    /// read: u4 [202240][6656], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [202240][416], at a multiple of 16
    pub scales: Spot,
    /// read: half [6656], at a multiple of 16
    pub weight: Spot,
    /// written: f32 [chats * block][6656], at a multiple of 4
    pub past: Spot,
    /// written: half [chats * block][6656], at a multiple of 16
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawBegin {
    chats: i32,
    block: i32,
    scale: f32,
    anchor: u64,
    codes: u64,
    scales: u64,
    weight: u64,
    past: u64,
    hidden: u64,
}
const _: () = assert!(size_of::<RawBegin>() == 64 && std::mem::offset_of!(RawBegin, hidden) == 56);

impl Begin {
    pub const NAME: &'static str = "draft_begin";

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(4, &[whole(202240), whole(6656)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(8, &[whole(202240), whole(416)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(6656)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        self.anchor.takes("anchor", Self::anchor_bytes(self.chats), 4)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.chats, self.block), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.chats, self.block), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "anchor", self.anchor.first(Self::anchor_bytes(self.chats))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::Out, "past", self.past.first(Self::past_bytes(self.chats, self.block))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.chats, self.block))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBegin> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBegin {
            chats: self.chats,
            block: self.block,
            scale: self.scale,
            anchor: ground.address(self.anchor)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            weight: ground.address(self.weight)?,
            past: ground.address(self.past)?,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.begin)(&raw, queue) }, of.why)
    }
}

/// Gather accepted Muse target rows before any overlapping write, including all four scales of each Ink head
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShiftEight {
    /// 1..=64
    pub rows: i32,
    /// 1..=52
    pub layers: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// read: i32 [rows], at a multiple of 4
    pub source: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub to: Spot,
    /// read and written: u8 [2][layers][slots][kv_heads][144], at a multiple of 16
    pub pool: Spot,
}

#[repr(C)]
pub(crate) struct RawShiftEight {
    rows: i32,
    layers: i32,
    slots: i32,
    kv_heads: i32,
    source: u64,
    to: u64,
    pool: u64,
}
const _: () = assert!(size_of::<RawShiftEight>() == 40 && std::mem::offset_of!(RawShiftEight, pool) == 32);

impl ShiftEight {
    pub const NAME: &'static str = "draft_shift_eight";

    /// So many bytes `source` has; none if the numbers make no size.
    pub fn source_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `to` has; none if the numbers make no size.
    pub fn to_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `pool` has; none if the numbers make no size.
    pub fn pool_bytes(layers: i32, slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(8, &[whole(2), whole(layers), whole(slots), whole(kv_heads), whole(144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("layers", &[self.layers], 1..=52)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        self.source.takes("source", Self::source_bytes(self.rows), 4)?;
        self.to.takes("to", Self::to_bytes(self.rows), 4)?;
        self.pool.takes("pool", Self::pool_bytes(self.layers, self.slots, self.kv_heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "source", self.source.first(Self::source_bytes(self.rows))),
            (Use::In, "to", self.to.first(Self::to_bytes(self.rows))),
            (Use::InOut, "pool", self.pool.first(Self::pool_bytes(self.layers, self.slots, self.kv_heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawShiftEight> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawShiftEight {
            rows: self.rows,
            layers: self.layers,
            slots: self.slots,
            kv_heads: self.kv_heads,
            source: ground.address(self.source)?,
            to: ground.address(self.to)?,
            pool: ground.address(self.pool)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.shift_eight)(&raw, queue) }, of.why)
    }
}

/// Half matrix for the dynamic filter (1664) or selector (256)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Project {
    /// 1..=256
    pub rows: i32,
    /// 256..=1664
    pub columns: i32,
    /// read: half [rows][6656], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][6656], at a multiple of 16
    pub weight: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawProject {
    rows: i32,
    columns: i32,
    input: u64,
    weight: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawProject>() == 32 && std::mem::offset_of!(RawProject, output) == 24);

impl Project {
    pub const NAME: &'static str = "draft_project";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(6656)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=256)?;
        range("columns", &[self.columns], 256..=1664)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes(self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawProject> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawProject {
            rows: self.rows,
            columns: self.columns,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.project)(&raw, queue) }, of.why)
    }
}

/// One side of a two-tap causal convolution per chat, groups of sixteen
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Filter {
    /// 1..=16
    pub chats: i32,
    /// 2..=16
    pub block: i32,
    /// 0..=1
    pub side: i32,
    pub scale: f32,
    /// read: half [chats * block][6656], at a multiple of 16
    pub input: Spot,
    /// read: half [chats * block][2][2][416], at a multiple of 16
    pub delta: Spot,
    /// read: half [2][2][6656], at a multiple of 16
    pub base: Spot,
    /// read: f32 [chats * block], at a multiple of 4; may be missing
    pub restore: Option<Spot>,
    /// written: half [chats * block][6656], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFilter {
    chats: i32,
    block: i32,
    side: i32,
    scale: f32,
    input: u64,
    delta: u64,
    base: u64,
    restore: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFilter>() == 56 && std::mem::offset_of!(RawFilter, output) == 48);

impl Filter {
    pub const NAME: &'static str = "draft_filter";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// So many bytes `delta` has; none if the numbers make no size.
    pub fn delta_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(2), whole(2), whole(416)])
    }

    /// So many bytes `base` has; none if the numbers make no size.
    pub fn base_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(2), whole(6656)])
    }

    /// So many bytes `restore` has; none if the numbers make no size.
    pub fn restore_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(block))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        range("side", &[self.side], 0..=1)?;
        self.input.takes("input", Self::input_bytes(self.chats, self.block), 16)?;
        self.delta.takes("delta", Self::delta_bytes(self.chats, self.block), 16)?;
        self.base.takes("base", Self::base_bytes(), 16)?;
        self.restore.map_or(Ok(()), |spot| spot.takes("restore", Self::restore_bytes(self.chats, self.block), 4))?;
        self.output.takes("output", Self::output_bytes(self.chats, self.block), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.chats, self.block)))),
            Some((Use::In, "delta", self.delta.first(Self::delta_bytes(self.chats, self.block)))),
            Some((Use::In, "base", self.base.first(Self::base_bytes()))),
            self.restore.map(|spot| (Use::In, "restore", spot.first(Self::restore_bytes(self.chats, self.block)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.chats, self.block)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFilter> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFilter {
            chats: self.chats,
            block: self.block,
            side: self.side,
            scale: self.scale,
            input: ground.address(self.input)?,
            delta: ground.address(self.delta)?,
            base: ground.address(self.base)?,
            restore: self.restore.map_or(Ok(0), |spot| ground.address(spot))?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.filter)(&raw, queue) }, of.why)
    }
}

/// Add filtered update times 256 to the residual, round to BF16 and normalize for the next part
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Join {
    /// 2..=256
    pub rows: i32,
    /// read: half [rows][6656], at a multiple of 16
    pub input: Spot,
    /// read: half [6656], at a multiple of 16
    pub weight: Spot,
    /// read and written: f32 [rows][6656], at a multiple of 4
    pub past: Spot,
    /// written: half [rows][6656], at a multiple of 16
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawJoin {
    rows: i32,
    input: u64,
    weight: u64,
    past: u64,
    hidden: u64,
}
const _: () = assert!(size_of::<RawJoin>() == 40 && std::mem::offset_of!(RawJoin, hidden) == 32);

impl Join {
    pub const NAME: &'static str = "draft_join";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(6656)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6656)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=256)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::InOut, "past", self.past.first(Self::past_bytes(self.rows))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawJoin> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawJoin {
            rows: self.rows,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            past: ground.address(self.past)?,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.join)(&raw, queue) }, of.why)
    }
}

/// Restore gate and up times 32. SiLU times up, scaled into the range of a half
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Product {
    /// 2..=256
    pub rows: i32,
    /// 4992..=19968. 19,968, or a card's half or quarter of them
    pub columns: i32,
    /// read: half [rows][columns], at a multiple of 16
    pub gate: Spot,
    /// read: half [rows][columns], at a multiple of 16
    pub up: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
    /// written: f32 [rows], at a multiple of 4; may be missing
    pub restore: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawProduct {
    rows: i32,
    columns: i32,
    gate: u64,
    up: u64,
    output: u64,
    restore: u64,
}
const _: () = assert!(size_of::<RawProduct>() == 40 && std::mem::offset_of!(RawProduct, restore) == 32);

impl Product {
    pub const NAME: &'static str = "draft_product";

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `restore` has; none if the numbers make no size.
    pub fn restore_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=256)?;
        range("columns", &[self.columns], 4992..=19968)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.columns), 16)?;
        self.up.takes("up", Self::up_bytes(self.rows, self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        self.restore.map_or(Ok(()), |spot| spot.takes("restore", Self::restore_bytes(self.rows), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.columns)))),
            Some((Use::In, "up", self.up.first(Self::up_bytes(self.rows, self.columns)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns)))),
            self.restore.map(|spot| (Use::Out, "restore", spot.first(Self::restore_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawProduct> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawProduct {
            rows: self.rows,
            columns: self.columns,
            gate: ground.address(self.gate)?,
            up: ground.address(self.up)?,
            output: ground.address(self.output)?,
            restore: self.restore.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.product)(&raw, queue) }, of.why)
    }
}

/// Normalize queries and temporary keys and apply the absolute position in each block
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turn {
    /// 1..=16
    pub chats: i32,
    /// 2..=16
    pub block: i32,
    /// read: i32 [chats], at a multiple of 4; may be missing
    pub extra: Option<Spot>,
    /// read: f32 [chats][block + 7][128], at a multiple of 16
    pub angles: Spot,
    /// read: half [128], at a multiple of 16
    pub q_norm: Spot,
    /// read: half [128], at a multiple of 16
    pub k_norm: Spot,
    /// read and written: half [chats * block][32][128], at a multiple of 16
    pub q: Spot,
    /// read and written: half [chats * block][8][128], at a multiple of 16
    pub k: Spot,
}

#[repr(C)]
pub(crate) struct RawTurn {
    chats: i32,
    block: i32,
    extra: u64,
    angles: u64,
    q_norm: u64,
    k_norm: u64,
    q: u64,
    k: u64,
}
const _: () = assert!(size_of::<RawTurn>() == 56 && std::mem::offset_of!(RawTurn, k) == 48);

impl Turn {
    pub const NAME: &'static str = "draft_turn";

    /// So many bytes `extra` has; none if the numbers make no size.
    pub fn extra_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(32, &[whole(chats), plus(whole(block), whole(7)), whole(128)])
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
    pub fn q_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(32), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(8), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        self.extra.map_or(Ok(()), |spot| spot.takes("extra", Self::extra_bytes(self.chats), 4))?;
        self.angles.takes("angles", Self::angles_bytes(self.chats, self.block), 16)?;
        self.q_norm.takes("q_norm", Self::q_norm_bytes(), 16)?;
        self.k_norm.takes("k_norm", Self::k_norm_bytes(), 16)?;
        self.q.takes("q", Self::q_bytes(self.chats, self.block), 16)?;
        self.k.takes("k", Self::k_bytes(self.chats, self.block), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.extra.map(|spot| (Use::In, "extra", spot.first(Self::extra_bytes(self.chats)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.chats, self.block)))),
            Some((Use::In, "q_norm", self.q_norm.first(Self::q_norm_bytes()))),
            Some((Use::In, "k_norm", self.k_norm.first(Self::k_norm_bytes()))),
            Some((Use::InOut, "q", self.q.first(Self::q_bytes(self.chats, self.block)))),
            Some((Use::InOut, "k", self.k.first(Self::k_bytes(self.chats, self.block)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTurn> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTurn {
            chats: self.chats,
            block: self.block,
            extra: self.extra.map_or(Ok(0), |spot| ground.address(spot))?,
            angles: ground.address(self.angles)?,
            q_norm: ground.address(self.q_norm)?,
            k_norm: ground.address(self.k_norm)?,
            q: ground.address(self.q)?,
            k: ground.address(self.k)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.turn)(&raw, queue) }, of.why)
    }
}

/// Partial softmax over confirmed context and the separate noncausal block of each chat
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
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
    /// read: i32 [tables][pages], at a multiple of 4
    pub table: Spot,
    /// read: half [slots][8][128], at a multiple of 16
    pub keys: Spot,
    /// read: half [slots][8][128], at a multiple of 16
    pub values: Spot,
    /// read: half [chats * block][32][128], at a multiple of 16
    pub q: Spot,
    /// read: half [chats * block][8][128], at a multiple of 16
    pub k: Spot,
    /// read: half [chats * block][8][128], at a multiple of 16
    pub v: Spot,
    /// written: f32 [chats * block][32][20][130], at a multiple of 16
    pub sums: Spot,
}

#[repr(C)]
pub(crate) struct RawLook {
    chats: i32,
    block: i32,
    slots: i32,
    pages: i32,
    tables: i32,
    requests: u64,
    extra: u64,
    table: u64,
    keys: u64,
    values: u64,
    q: u64,
    k: u64,
    v: u64,
    sums: u64,
}
const _: () = assert!(size_of::<RawLook>() == 96 && std::mem::offset_of!(RawLook, sums) == 88);

impl Look {
    pub const NAME: &'static str = "draft_look";

    /// So many bytes `requests` has; none if the numbers make no size.
    pub fn requests_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(5)])
    }

    /// So many bytes `extra` has; none if the numbers make no size.
    pub fn extra_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(tables: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(tables), whole(pages)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(32), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(8), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(8), whole(128)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(block)), whole(32), whole(20), whole(130)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        range("slots", &[self.slots], 16..=134217728)?;
        range("pages", &[self.pages], 1..=8388608)?;
        range("tables", &[self.tables], 1..=65)?;
        self.requests.takes("requests", Self::requests_bytes(self.chats), 4)?;
        self.extra.map_or(Ok(()), |spot| spot.takes("extra", Self::extra_bytes(self.chats), 4))?;
        self.table.takes("table", Self::table_bytes(self.tables, self.pages), 4)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots), 16)?;
        self.q.takes("q", Self::q_bytes(self.chats, self.block), 16)?;
        self.k.takes("k", Self::k_bytes(self.chats, self.block), 16)?;
        self.v.takes("v", Self::v_bytes(self.chats, self.block), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.chats, self.block), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "requests", self.requests.first(Self::requests_bytes(self.chats)))),
            self.extra.map(|spot| (Use::In, "extra", spot.first(Self::extra_bytes(self.chats)))),
            Some((Use::In, "table", self.table.first(Self::table_bytes(self.tables, self.pages)))),
            Some((Use::In, "keys", self.keys.first(Self::keys_bytes(self.slots)))),
            Some((Use::In, "values", self.values.first(Self::values_bytes(self.slots)))),
            Some((Use::In, "q", self.q.first(Self::q_bytes(self.chats, self.block)))),
            Some((Use::In, "k", self.k.first(Self::k_bytes(self.chats, self.block)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.chats, self.block)))),
            Some((Use::Out, "sums", self.sums.first(Self::sums_bytes(self.chats, self.block)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLook> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLook {
            chats: self.chats,
            block: self.block,
            slots: self.slots,
            pages: self.pages,
            tables: self.tables,
            requests: ground.address(self.requests)?,
            extra: self.extra.map_or(Ok(0), |spot| ground.address(spot))?,
            table: ground.address(self.table)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            q: ground.address(self.q)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            sums: ground.address(self.sums)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.look)(&raw, queue) }, of.why)
    }
}

/// Combine the 32 attention sums of each query
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Collect {
    /// 2..=256
    pub rows: i32,
    /// read: f32 [rows][32][20][130], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][32][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawCollect {
    rows: i32,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawCollect>() == 24 && std::mem::offset_of!(RawCollect, output) == 16);

impl Collect {
    pub const NAME: &'static str = "draft_collect";

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(32), whole(20), whole(130)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=256)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawCollect> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawCollect {
            rows: self.rows,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.collect)(&raw, queue) }, of.why)
    }
}

/// Drop the first hidden row of each block before the shared head and selector
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Masks {
    /// 1..=16
    pub chats: i32,
    /// 2..=16
    pub block: i32,
    /// read: half [chats * block][6656], at a multiple of 16
    pub hidden: Spot,
    /// written: half [chats * (block - 1)][6656], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawMasks {
    chats: i32,
    block: i32,
    hidden: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawMasks>() == 24 && std::mem::offset_of!(RawMasks, output) == 16);

impl Masks {
    pub const NAME: &'static str = "draft_masks";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), less(whole(block), whole(1))), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.chats, self.block), 16)?;
        self.output.takes("output", Self::output_bytes(self.chats, self.block), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.chats, self.block))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.chats, self.block))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawMasks> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawMasks {
            chats: self.chats,
            block: self.block,
            hidden: ground.address(self.hidden)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.masks)(&raw, queue) }, of.why)
    }
}

/// Keep the sixteen largest raw logits in each region of a mask
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lists {
    /// 1..=240
    pub steps: i32,
    /// read: half [steps][202240], at a multiple of 16
    pub logits: Spot,
    /// written: u64 [steps][256][16], at a multiple of 8
    pub partial: Spot,
}

#[repr(C)]
pub(crate) struct RawLists {
    steps: i32,
    logits: u64,
    partial: u64,
}
const _: () = assert!(size_of::<RawLists>() == 24 && std::mem::offset_of!(RawLists, partial) == 16);

impl Lists {
    pub const NAME: &'static str = "draft_lists";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(steps: i32) -> Option<u64> {
        bytes(16, &[whole(steps), whole(202240)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(steps: i32) -> Option<u64> {
        bytes(64, &[whole(steps), whole(256), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 1..=240)?;
        self.logits.takes("logits", Self::logits_bytes(self.steps), 16)?;
        self.partial.takes("partial", Self::partial_bytes(self.steps), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.steps))),
            (Use::Out, "partial", self.partial.first(Self::partial_bytes(self.steps))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLists> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLists {
            steps: self.steps,
            logits: ground.address(self.logits)?,
            partial: ground.address(self.partial)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.lists)(&raw, queue) }, of.why)
    }
}

/// Merge candidate lists per mask. Lower word wins ties
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rank {
    /// 1..=240
    pub steps: i32,
    /// read: half [steps][202240], at a multiple of 16
    pub logits: Spot,
    /// read: u64 [steps][256][16], at a multiple of 8
    pub partial: Spot,
    /// written: i32 [steps][16], at a multiple of 4
    pub ids: Spot,
    /// written: f32 [steps][16], at a multiple of 4
    pub scores: Spot,
}

#[repr(C)]
pub(crate) struct RawRank {
    steps: i32,
    logits: u64,
    partial: u64,
    ids: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawRank>() == 40 && std::mem::offset_of!(RawRank, scores) == 32);

impl Rank {
    pub const NAME: &'static str = "draft_rank";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(steps: i32) -> Option<u64> {
        bytes(16, &[whole(steps), whole(202240)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(steps: i32) -> Option<u64> {
        bytes(64, &[whole(steps), whole(256), whole(16)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(steps: i32) -> Option<u64> {
        bytes(32, &[whole(steps), whole(16)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(steps: i32) -> Option<u64> {
        bytes(32, &[whole(steps), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 1..=240)?;
        self.logits.takes("logits", Self::logits_bytes(self.steps), 16)?;
        self.partial.takes("partial", Self::partial_bytes(self.steps), 8)?;
        self.ids.takes("ids", Self::ids_bytes(self.steps), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.steps), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.steps))),
            (Use::In, "partial", self.partial.first(Self::partial_bytes(self.steps))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.steps))),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes(self.steps))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRank> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRank {
            steps: self.steps,
            logits: ground.address(self.logits)?,
            partial: ground.address(self.partial)?,
            ids: ground.address(self.ids)?,
            scores: ground.address(self.scores)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.rank)(&raw, queue) }, of.why)
    }
}

/// Add the rank-256 selector score to each possible transition
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edges {
    /// 1..=16
    pub chats: i32,
    /// 1..=15
    pub steps: i32,
    /// read: i32 [chats], at a multiple of 4
    pub anchor: Spot,
    /// read: i32 [chats * steps][16], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [chats * steps][16], at a multiple of 4
    pub scores: Spot,
    /// read: half [chats * steps][256], at a multiple of 16
    pub projected: Spot,
    /// read: half [202240][256], at a multiple of 16
    pub before: Spot,
    /// read: half [202240][256], at a multiple of 16
    pub after: Spot,
    /// written: f32 [chats * steps][16][16], at a multiple of 4
    pub edges: Spot,
}

#[repr(C)]
pub(crate) struct RawEdges {
    chats: i32,
    steps: i32,
    anchor: u64,
    ids: u64,
    scores: u64,
    projected: u64,
    before: u64,
    after: u64,
    edges: u64,
}
const _: () = assert!(size_of::<RawEdges>() == 64 && std::mem::offset_of!(RawEdges, edges) == 56);

impl Edges {
    pub const NAME: &'static str = "draft_edges";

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

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes() -> Option<u64> {
        bytes(16, &[whole(202240), whole(256)])
    }

    /// So many bytes `after` has; none if the numbers make no size.
    pub fn after_bytes() -> Option<u64> {
        bytes(16, &[whole(202240), whole(256)])
    }

    /// So many bytes `edges` has; none if the numbers make no size.
    pub fn edges_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(steps)), whole(16), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 1..=16)?;
        range("steps", &[self.steps], 1..=15)?;
        self.anchor.takes("anchor", Self::anchor_bytes(self.chats), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.chats, self.steps), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.chats, self.steps), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.chats, self.steps), 16)?;
        self.before.takes("before", Self::before_bytes(), 16)?;
        self.after.takes("after", Self::after_bytes(), 16)?;
        self.edges.takes("edges", Self::edges_bytes(self.chats, self.steps), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "anchor", self.anchor.first(Self::anchor_bytes(self.chats))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.chats, self.steps))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.chats, self.steps))),
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.chats, self.steps))),
            (Use::In, "before", self.before.first(Self::before_bytes())),
            (Use::In, "after", self.after.first(Self::after_bytes())),
            (Use::Out, "edges", self.edges.first(Self::edges_bytes(self.chats, self.steps))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEdges> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEdges {
            chats: self.chats,
            steps: self.steps,
            anchor: ground.address(self.anchor)?,
            ids: ground.address(self.ids)?,
            scores: ground.address(self.scores)?,
            projected: ground.address(self.projected)?,
            before: ground.address(self.before)?,
            after: ground.address(self.after)?,
            edges: ground.address(self.edges)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.edges)(&raw, queue) }, of.why)
    }
}

/// One chain or tree of guesses per chat, the surest first, each with its chance. The noise of the target's next draws is known and counts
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
    /// read: f32 [chats * steps][16][16], at a multiple of 4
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
    edges: u64,
    answer: u64,
}
const _: () = assert!(size_of::<RawPropose>() == 96 && std::mem::offset_of!(RawPropose, answer) == 88);

impl Propose {
    pub const NAME: &'static str = "draft_propose";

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
            Some((Use::In, "edges", self.edges.first(Self::edges_bytes(self.chats, self.steps)))),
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
            edges: ground.address(self.edges)?,
            answer: ground.address(self.answer)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.propose)(&raw, queue) }, of.why)
    }
}

/// Put one target residual in its columns of the fc input
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizedTap {
    /// 2048..=6656
    pub hidden: i32,
    /// 1..=4096
    pub rows: i32,
    /// 0..=4
    pub tap: i32,
    /// read: half [rows][hidden], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][5][hidden], at a multiple of 16. writes only [row][tap], all five calls precede fc
    pub taps: Spot,
}

#[repr(C)]
pub(crate) struct RawSizedTap {
    hidden: i32,
    rows: i32,
    tap: i32,
    input: u64,
    taps: u64,
}
const _: () = assert!(size_of::<RawSizedTap>() == 32 && std::mem::offset_of!(RawSizedTap, taps) == 24);

impl SizedTap {
    pub const NAME: &'static str = "draft_sized_tap";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(hidden)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5), whole(hidden)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("hidden", &[self.hidden], 2048..=6656)?;
        range("rows", &[self.rows], 1..=4096)?;
        range("tap", &[self.tap], 0..=4)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.hidden), 16)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows, self.hidden), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.hidden))),
            (Use::Out, "taps", self.taps.first(Self::taps_bytes(self.rows, self.hidden))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSizedTap> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSizedTap {
            hidden: self.hidden,
            rows: self.rows,
            tap: self.tap,
            input: ground.address(self.input)?,
            taps: ground.address(self.taps)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sized_tap)(&raw, queue) }, of.why)
    }
}

/// Put one target residual in its columns of the ten-tap fc input
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizedTapTen {
    /// 2048..=6656
    pub hidden: i32,
    /// 1..=4096
    pub rows: i32,
    /// 0..=9
    pub tap: i32,
    /// read: half [rows][hidden], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][10][hidden], at a multiple of 16. writes only [row][tap], all ten calls precede fc
    pub taps: Spot,
}

#[repr(C)]
pub(crate) struct RawSizedTapTen {
    hidden: i32,
    rows: i32,
    tap: i32,
    input: u64,
    taps: u64,
}
const _: () = assert!(size_of::<RawSizedTapTen>() == 32 && std::mem::offset_of!(RawSizedTapTen, taps) == 24);

impl SizedTapTen {
    pub const NAME: &'static str = "draft_sized_tap_ten";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(hidden)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(10), whole(hidden)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("hidden", &[self.hidden], 2048..=6656)?;
        range("rows", &[self.rows], 1..=4096)?;
        range("tap", &[self.tap], 0..=9)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.hidden), 16)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows, self.hidden), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.hidden))),
            (Use::Out, "taps", self.taps.first(Self::taps_bytes(self.rows, self.hidden))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSizedTapTen> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSizedTapTen {
            hidden: self.hidden,
            rows: self.rows,
            tap: self.tap,
            input: ground.address(self.input)?,
            taps: ground.address(self.taps)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sized_tap_ten)(&raw, queue) }, of.why)
    }
}

/// Project five adjacent target taps with a dense fc matrix
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfFeatures {
    /// 2048..=6656
    pub hidden: i32,
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][5][hidden], at a multiple of 16
    pub taps: Spot,
    /// read: half [hidden][5 * hidden], at a multiple of 16
    pub weight: Spot,
    /// written: half [rows][hidden], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawHalfFeatures {
    hidden: i32,
    rows: i32,
    taps: u64,
    weight: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawHalfFeatures>() == 32 && std::mem::offset_of!(RawHalfFeatures, output) == 24);

impl HalfFeatures {
    pub const NAME: &'static str = "draft_half_features";

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5), whole(hidden)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(hidden: i32) -> Option<u64> {
        bytes(16, &[whole(hidden), times(whole(5), whole(hidden))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(hidden)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("hidden", &[self.hidden], 2048..=6656)?;
        range("rows", &[self.rows], 1..=4096)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows, self.hidden), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.hidden), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.hidden), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "taps", self.taps.first(Self::taps_bytes(self.rows, self.hidden))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes(self.hidden))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.hidden))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawHalfFeatures> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawHalfFeatures {
            hidden: self.hidden,
            rows: self.rows,
            taps: ground.address(self.taps)?,
            weight: ground.address(self.weight)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.half_features)(&raw, queue) }, of.why)
    }
}

/// Project ten adjacent target taps with a dense fc matrix
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfFeaturesTen {
    /// 2048..=2048
    pub hidden: i32,
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][10][hidden], at a multiple of 16
    pub taps: Spot,
    /// read: half [hidden][10 * hidden], at a multiple of 16
    pub weight: Spot,
    /// written: half [rows][hidden], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawHalfFeaturesTen {
    hidden: i32,
    rows: i32,
    taps: u64,
    weight: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawHalfFeaturesTen>() == 32 && std::mem::offset_of!(RawHalfFeaturesTen, output) == 24);

impl HalfFeaturesTen {
    pub const NAME: &'static str = "draft_half_features_ten";

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(10), whole(hidden)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(hidden: i32) -> Option<u64> {
        bytes(16, &[whole(hidden), times(whole(10), whole(hidden))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(hidden)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("hidden", &[self.hidden], 2048..=2048)?;
        range("rows", &[self.rows], 1..=4096)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows, self.hidden), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.hidden), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.hidden), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "taps", self.taps.first(Self::taps_bytes(self.rows, self.hidden))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes(self.hidden))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.hidden))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawHalfFeaturesTen> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawHalfFeaturesTen {
            hidden: self.hidden,
            rows: self.rows,
            taps: ground.address(self.taps)?,
            weight: ground.address(self.weight)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.half_features_ten)(&raw, queue) }, of.why)
    }
}

/// One side of a two-tap causal convolution per chat, groups of sixteen
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizedFilter {
    /// 2048..=6656
    pub hidden: i32,
    /// 1..=16
    pub chats: i32,
    /// 2..=16
    pub block: i32,
    /// 0..=1
    pub side: i32,
    pub scale: f32,
    /// read: half [chats * block][hidden], at a multiple of 16
    pub input: Spot,
    /// read: half [chats * block][2][2][hidden / 16], at a multiple of 16
    pub delta: Spot,
    /// read: half [2][2][hidden], at a multiple of 16
    pub base: Spot,
    /// read: f32 [chats * block], at a multiple of 4; may be missing
    pub restore: Option<Spot>,
    /// written: half [chats * block][hidden], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSizedFilter {
    hidden: i32,
    chats: i32,
    block: i32,
    side: i32,
    scale: f32,
    input: u64,
    delta: u64,
    base: u64,
    restore: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSizedFilter>() == 64 && std::mem::offset_of!(RawSizedFilter, output) == 56);

impl SizedFilter {
    pub const NAME: &'static str = "draft_sized_filter";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(chats: i32, block: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(hidden)])
    }

    /// So many bytes `delta` has; none if the numbers make no size.
    pub fn delta_bytes(chats: i32, block: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(2), whole(2), over(whole(hidden), whole(16))])
    }

    /// So many bytes `base` has; none if the numbers make no size.
    pub fn base_bytes(hidden: i32) -> Option<u64> {
        bytes(16, &[whole(2), whole(2), whole(hidden)])
    }

    /// So many bytes `restore` has; none if the numbers make no size.
    pub fn restore_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(block))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(chats: i32, block: i32, hidden: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(hidden)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("hidden", &[self.hidden], 2048..=6656)?;
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        range("side", &[self.side], 0..=1)?;
        self.input.takes("input", Self::input_bytes(self.chats, self.block, self.hidden), 16)?;
        self.delta.takes("delta", Self::delta_bytes(self.chats, self.block, self.hidden), 16)?;
        self.base.takes("base", Self::base_bytes(self.hidden), 16)?;
        self.restore.map_or(Ok(()), |spot| spot.takes("restore", Self::restore_bytes(self.chats, self.block), 4))?;
        self.output.takes("output", Self::output_bytes(self.chats, self.block, self.hidden), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.chats, self.block, self.hidden)))),
            Some((Use::In, "delta", self.delta.first(Self::delta_bytes(self.chats, self.block, self.hidden)))),
            Some((Use::In, "base", self.base.first(Self::base_bytes(self.hidden)))),
            self.restore.map(|spot| (Use::In, "restore", spot.first(Self::restore_bytes(self.chats, self.block)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.chats, self.block, self.hidden)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSizedFilter> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSizedFilter {
            hidden: self.hidden,
            chats: self.chats,
            block: self.block,
            side: self.side,
            scale: self.scale,
            input: ground.address(self.input)?,
            delta: ground.address(self.delta)?,
            base: ground.address(self.base)?,
            restore: self.restore.map_or(Ok(0), |spot| ground.address(spot))?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sized_filter)(&raw, queue) }, of.why)
    }
}

/// Normalize queries and temporary keys and apply the absolute position in each block
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizedTurn {
    /// 16..=32
    pub queries: i32,
    /// 2..=8
    pub keys: i32,
    pub epsilon: f32,
    /// 1..=16
    pub chats: i32,
    /// 2..=16
    pub block: i32,
    /// read: i32 [chats], at a multiple of 4; may be missing
    pub extra: Option<Spot>,
    /// read: f32 [chats][block + 7][128], at a multiple of 16
    pub angles: Spot,
    /// read: half [128], at a multiple of 16
    pub q_norm: Spot,
    /// read: half [128], at a multiple of 16
    pub k_norm: Spot,
    /// read and written: half [chats * block][queries][128], at a multiple of 16
    pub q: Spot,
    /// read and written: half [chats * block][keys][128], at a multiple of 16
    pub k: Spot,
}

#[repr(C)]
pub(crate) struct RawSizedTurn {
    queries: i32,
    keys: i32,
    epsilon: f32,
    chats: i32,
    block: i32,
    extra: u64,
    angles: u64,
    q_norm: u64,
    k_norm: u64,
    q: u64,
    k: u64,
}
const _: () = assert!(size_of::<RawSizedTurn>() == 72 && std::mem::offset_of!(RawSizedTurn, k) == 64);

impl SizedTurn {
    pub const NAME: &'static str = "draft_sized_turn";

    /// So many bytes `extra` has; none if the numbers make no size.
    pub fn extra_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(32, &[whole(chats), plus(whole(block), whole(7)), whole(128)])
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
    pub fn q_bytes(chats: i32, block: i32, queries: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(queries), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(chats: i32, block: i32, keys: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(keys), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("queries", &[self.queries], 16..=32)?;
        range("keys", &[self.keys], 2..=8)?;
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        self.extra.map_or(Ok(()), |spot| spot.takes("extra", Self::extra_bytes(self.chats), 4))?;
        self.angles.takes("angles", Self::angles_bytes(self.chats, self.block), 16)?;
        self.q_norm.takes("q_norm", Self::q_norm_bytes(), 16)?;
        self.k_norm.takes("k_norm", Self::k_norm_bytes(), 16)?;
        self.q.takes("q", Self::q_bytes(self.chats, self.block, self.queries), 16)?;
        self.k.takes("k", Self::k_bytes(self.chats, self.block, self.keys), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.extra.map(|spot| (Use::In, "extra", spot.first(Self::extra_bytes(self.chats)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.chats, self.block)))),
            Some((Use::In, "q_norm", self.q_norm.first(Self::q_norm_bytes()))),
            Some((Use::In, "k_norm", self.k_norm.first(Self::k_norm_bytes()))),
            Some((Use::InOut, "q", self.q.first(Self::q_bytes(self.chats, self.block, self.queries)))),
            Some((Use::InOut, "k", self.k.first(Self::k_bytes(self.chats, self.block, self.keys)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSizedTurn> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSizedTurn {
            queries: self.queries,
            keys: self.keys,
            epsilon: self.epsilon,
            chats: self.chats,
            block: self.block,
            extra: self.extra.map_or(Ok(0), |spot| ground.address(spot))?,
            angles: ground.address(self.angles)?,
            q_norm: ground.address(self.q_norm)?,
            k_norm: ground.address(self.k_norm)?,
            q: ground.address(self.q)?,
            k: ground.address(self.k)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sized_turn)(&raw, queue) }, of.why)
    }
}

/// Keep the sixteen largest raw logits in each region of a mask
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizedLists {
    /// 202240..=262144
    pub vocab: i32,
    /// 1..=262144
    pub words: i32,
    /// 1..=240
    pub steps: i32,
    /// read: half [steps][vocab], at a multiple of 16
    pub logits: Spot,
    /// written: u64 [steps][256][16], at a multiple of 8
    pub partial: Spot,
}

#[repr(C)]
pub(crate) struct RawSizedLists {
    vocab: i32,
    words: i32,
    steps: i32,
    logits: u64,
    partial: u64,
}
const _: () = assert!(size_of::<RawSizedLists>() == 32 && std::mem::offset_of!(RawSizedLists, partial) == 24);

impl SizedLists {
    pub const NAME: &'static str = "draft_sized_lists";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(steps: i32, vocab: i32) -> Option<u64> {
        bytes(16, &[whole(steps), whole(vocab)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(steps: i32) -> Option<u64> {
        bytes(64, &[whole(steps), whole(256), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("vocab", &[self.vocab], 202240..=262144)?;
        range("words", &[self.words], 1..=262144)?;
        range("steps", &[self.steps], 1..=240)?;
        self.logits.takes("logits", Self::logits_bytes(self.steps, self.vocab), 16)?;
        self.partial.takes("partial", Self::partial_bytes(self.steps), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.steps, self.vocab))),
            (Use::Out, "partial", self.partial.first(Self::partial_bytes(self.steps))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSizedLists> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSizedLists {
            vocab: self.vocab,
            words: self.words,
            steps: self.steps,
            logits: ground.address(self.logits)?,
            partial: ground.address(self.partial)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sized_lists)(&raw, queue) }, of.why)
    }
}

/// Merge candidate lists per mask. Lower word wins ties
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizedRank {
    /// 202240..=262144
    pub vocab: i32,
    /// 1..=262144
    pub words: i32,
    /// 1..=240
    pub steps: i32,
    /// read: half [steps][vocab], at a multiple of 16
    pub logits: Spot,
    /// read: u64 [steps][256][16], at a multiple of 8
    pub partial: Spot,
    /// written: i32 [steps][16], at a multiple of 4
    pub ids: Spot,
    /// written: f32 [steps][16], at a multiple of 4
    pub scores: Spot,
}

#[repr(C)]
pub(crate) struct RawSizedRank {
    vocab: i32,
    words: i32,
    steps: i32,
    logits: u64,
    partial: u64,
    ids: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawSizedRank>() == 48 && std::mem::offset_of!(RawSizedRank, scores) == 40);

impl SizedRank {
    pub const NAME: &'static str = "draft_sized_rank";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(steps: i32, vocab: i32) -> Option<u64> {
        bytes(16, &[whole(steps), whole(vocab)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(steps: i32) -> Option<u64> {
        bytes(64, &[whole(steps), whole(256), whole(16)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(steps: i32) -> Option<u64> {
        bytes(32, &[whole(steps), whole(16)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(steps: i32) -> Option<u64> {
        bytes(32, &[whole(steps), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("vocab", &[self.vocab], 202240..=262144)?;
        range("words", &[self.words], 1..=262144)?;
        range("steps", &[self.steps], 1..=240)?;
        self.logits.takes("logits", Self::logits_bytes(self.steps, self.vocab), 16)?;
        self.partial.takes("partial", Self::partial_bytes(self.steps), 8)?;
        self.ids.takes("ids", Self::ids_bytes(self.steps), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.steps), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.steps, self.vocab))),
            (Use::In, "partial", self.partial.first(Self::partial_bytes(self.steps))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.steps))),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes(self.steps))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSizedRank> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSizedRank {
            vocab: self.vocab,
            words: self.words,
            steps: self.steps,
            logits: ground.address(self.logits)?,
            partial: ground.address(self.partial)?,
            ids: ground.address(self.ids)?,
            scores: ground.address(self.scores)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sized_rank)(&raw, queue) }, of.why)
    }
}

/// Add the rank-256 selector score to each possible transition
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizedEdges {
    /// 202240..=262144
    pub vocab: i32,
    /// 1..=262144
    pub words: i32,
    /// 1..=16
    pub chats: i32,
    /// 1..=15
    pub steps: i32,
    /// read: i32 [chats], at a multiple of 4
    pub anchor: Spot,
    /// read: i32 [chats * steps][16], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [chats * steps][16], at a multiple of 4
    pub scores: Spot,
    /// read: half [chats * steps][256], at a multiple of 16
    pub projected: Spot,
    /// read: half [vocab][256], at a multiple of 16
    pub before: Spot,
    /// read: half [vocab][256], at a multiple of 16
    pub after: Spot,
    /// written: f32 [chats * steps][16][16], at a multiple of 4
    pub edges: Spot,
}

#[repr(C)]
pub(crate) struct RawSizedEdges {
    vocab: i32,
    words: i32,
    chats: i32,
    steps: i32,
    anchor: u64,
    ids: u64,
    scores: u64,
    projected: u64,
    before: u64,
    after: u64,
    edges: u64,
}
const _: () = assert!(size_of::<RawSizedEdges>() == 72 && std::mem::offset_of!(RawSizedEdges, edges) == 64);

impl SizedEdges {
    pub const NAME: &'static str = "draft_sized_edges";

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

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(vocab: i32) -> Option<u64> {
        bytes(16, &[whole(vocab), whole(256)])
    }

    /// So many bytes `after` has; none if the numbers make no size.
    pub fn after_bytes(vocab: i32) -> Option<u64> {
        bytes(16, &[whole(vocab), whole(256)])
    }

    /// So many bytes `edges` has; none if the numbers make no size.
    pub fn edges_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(steps)), whole(16), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("vocab", &[self.vocab], 202240..=262144)?;
        range("words", &[self.words], 1..=262144)?;
        range("chats", &[self.chats], 1..=16)?;
        range("steps", &[self.steps], 1..=15)?;
        self.anchor.takes("anchor", Self::anchor_bytes(self.chats), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.chats, self.steps), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.chats, self.steps), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.chats, self.steps), 16)?;
        self.before.takes("before", Self::before_bytes(self.vocab), 16)?;
        self.after.takes("after", Self::after_bytes(self.vocab), 16)?;
        self.edges.takes("edges", Self::edges_bytes(self.chats, self.steps), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "anchor", self.anchor.first(Self::anchor_bytes(self.chats))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.chats, self.steps))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.chats, self.steps))),
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.chats, self.steps))),
            (Use::In, "before", self.before.first(Self::before_bytes(self.vocab))),
            (Use::In, "after", self.after.first(Self::after_bytes(self.vocab))),
            (Use::Out, "edges", self.edges.first(Self::edges_bytes(self.chats, self.steps))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSizedEdges> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSizedEdges {
            vocab: self.vocab,
            words: self.words,
            chats: self.chats,
            steps: self.steps,
            anchor: ground.address(self.anchor)?,
            ids: ground.address(self.ids)?,
            scores: ground.address(self.scores)?,
            projected: ground.address(self.projected)?,
            before: ground.address(self.before)?,
            after: ground.address(self.after)?,
            edges: ground.address(self.edges)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sized_edges)(&raw, queue) }, of.why)
    }
}

/// Join shifted embedding and previous hidden for the next MTP step
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][3072], at a multiple of 16
    pub embedding: Spot,
    /// read: half [rows][3072], at a multiple of 16
    pub hidden: Spot,
    /// written: half [rows][6144], at a multiple of 16
    pub joined: Spot,
}

#[repr(C)]
pub(crate) struct RawPair {
    rows: i32,
    embedding: u64,
    hidden: u64,
    joined: u64,
}
const _: () = assert!(size_of::<RawPair>() == 32 && std::mem::offset_of!(RawPair, joined) == 24);

impl Pair {
    pub const NAME: &'static str = "draft_pair";

    /// So many bytes `embedding` has; none if the numbers make no size.
    pub fn embedding_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `joined` has; none if the numbers make no size.
    pub fn joined_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        self.embedding.takes("embedding", Self::embedding_bytes(self.rows), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.joined.takes("joined", Self::joined_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "embedding", self.embedding.first(Self::embedding_bytes(self.rows))),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::Out, "joined", self.joined.first(Self::joined_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPair> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPair {
            rows: self.rows,
            embedding: ground.address(self.embedding)?,
            hidden: ground.address(self.hidden)?,
            joined: ground.address(self.joined)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.pair)(&raw, queue) }, of.why)
    }
}

/// Shift post-norm target hidden by one within each user span
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prior {
    /// 1..=4096
    pub rows: i32,
    /// 1..=24
    pub groups: i32,
    /// 1..=24
    pub chats: i32,
    /// 16..=1048576
    pub pitch: i32,
    /// read: i32 [groups][4], at a multiple of 4. as for the mixers: first row, length, slot, bank to begin in * 16 + save prompt
    pub banked: Spot,
    /// read: i32 [rows][2], at a multiple of 4
    pub where_at: Spot,
    /// read: half [rows][3072], at a multiple of 16
    pub target: Spot,
    /// read and written: half [chats][10][3072], at a multiple of 16
    pub history: Spot,
    /// written: half [rows][3072], at a multiple of 16
    pub previous: Spot,
    /// written: i32 [rows], at a multiple of 4
    pub places: Spot,
}

#[repr(C)]
pub(crate) struct RawPrior {
    rows: i32,
    groups: i32,
    chats: i32,
    pitch: i32,
    banked: u64,
    where_at: u64,
    target: u64,
    history: u64,
    previous: u64,
    places: u64,
}
const _: () = assert!(size_of::<RawPrior>() == 64 && std::mem::offset_of!(RawPrior, places) == 56);

impl Prior {
    pub const NAME: &'static str = "draft_prior";

    /// So many bytes `banked` has; none if the numbers make no size.
    pub fn banked_bytes(groups: i32) -> Option<u64> {
        bytes(32, &[whole(groups), whole(4)])
    }

    /// So many bytes `where_at` has; none if the numbers make no size.
    pub fn where_at_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2)])
    }

    /// So many bytes `target` has; none if the numbers make no size.
    pub fn target_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[whole(chats), whole(10), whole(3072)])
    }

    /// So many bytes `previous` has; none if the numbers make no size.
    pub fn previous_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("groups", &[self.groups], 1..=24)?;
        range("chats", &[self.chats], 1..=24)?;
        range("pitch", &[self.pitch], 16..=1048576)?;
        self.banked.takes("banked", Self::banked_bytes(self.groups), 4)?;
        self.where_at.takes("where_at", Self::where_at_bytes(self.rows), 4)?;
        self.target.takes("target", Self::target_bytes(self.rows), 16)?;
        self.history.takes("history", Self::history_bytes(self.chats), 16)?;
        self.previous.takes("previous", Self::previous_bytes(self.rows), 16)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "banked", self.banked.first(Self::banked_bytes(self.groups))),
            (Use::In, "where_at", self.where_at.first(Self::where_at_bytes(self.rows))),
            (Use::In, "target", self.target.first(Self::target_bytes(self.rows))),
            (Use::InOut, "history", self.history.first(Self::history_bytes(self.chats))),
            (Use::Out, "previous", self.previous.first(Self::previous_bytes(self.rows))),
            (Use::Out, "places", self.places.first(Self::places_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPrior> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPrior {
            rows: self.rows,
            groups: self.groups,
            chats: self.chats,
            pitch: self.pitch,
            banked: ground.address(self.banked)?,
            where_at: ground.address(self.where_at)?,
            target: ground.address(self.target)?,
            history: ground.address(self.history)?,
            previous: ground.address(self.previous)?,
            places: ground.address(self.places)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.prior)(&raw, queue) }, of.why)
    }
}

/// Select the accepted end of each chain and advance a private MTP row
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Branch {
    /// 1..=4096
    pub rows: i32,
    /// 1..=24
    pub groups: i32,
    /// 1..=192
    pub asks: i32,
    /// 0..=2
    pub level: i32,
    /// 16..=1048576
    pub pitch: i32,
    /// read: i32 [groups][2], at a multiple of 4. first ask, ask count (0 none, 1 final prompt row)
    pub ranges: Spot,
    /// read: i32 [asks], at a multiple of 4
    pub ask: Spot,
    /// read: i32 [asks], at a multiple of 4
    pub best: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub tokens: Spot,
    /// read: i32 [rows][2], at a multiple of 4
    pub where_at: Spot,
    /// read: half [rows][3072], at a multiple of 16
    pub target: Spot,
    /// read: i32 [groups], at a multiple of 4; may be missing
    pub last: Option<Spot>,
    /// read: half [groups][3072], at a multiple of 16; may be missing
    pub hidden: Option<Spot>,
    /// written: i32 [groups], at a multiple of 4
    pub word: Spot,
    /// written: half [groups][3072], at a multiple of 16
    pub previous: Spot,
    /// written: i32 [groups][2], at a multiple of 4
    pub positions: Spot,
    /// written: i32 [groups], at a multiple of 4
    pub places: Spot,
    /// written: i32 [groups], at a multiple of 4
    pub order: Spot,
}

#[repr(C)]
pub(crate) struct RawBranch {
    rows: i32,
    groups: i32,
    asks: i32,
    level: i32,
    pitch: i32,
    ranges: u64,
    ask: u64,
    best: u64,
    tokens: u64,
    where_at: u64,
    target: u64,
    last: u64,
    hidden: u64,
    word: u64,
    previous: u64,
    positions: u64,
    places: u64,
    order: u64,
}
const _: () = assert!(size_of::<RawBranch>() == 128 && std::mem::offset_of!(RawBranch, order) == 120);

impl Branch {
    pub const NAME: &'static str = "draft_branch";

    /// So many bytes `ranges` has; none if the numbers make no size.
    pub fn ranges_bytes(groups: i32) -> Option<u64> {
        bytes(32, &[whole(groups), whole(2)])
    }

    /// So many bytes `ask` has; none if the numbers make no size.
    pub fn ask_bytes(asks: i32) -> Option<u64> {
        bytes(32, &[whole(asks)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(asks: i32) -> Option<u64> {
        bytes(32, &[whole(asks)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `where_at` has; none if the numbers make no size.
    pub fn where_at_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2)])
    }

    /// So many bytes `target` has; none if the numbers make no size.
    pub fn target_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `last` has; none if the numbers make no size.
    pub fn last_bytes(groups: i32) -> Option<u64> {
        bytes(32, &[whole(groups)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(groups), whole(3072)])
    }

    /// So many bytes `word` has; none if the numbers make no size.
    pub fn word_bytes(groups: i32) -> Option<u64> {
        bytes(32, &[whole(groups)])
    }

    /// So many bytes `previous` has; none if the numbers make no size.
    pub fn previous_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(groups), whole(3072)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(groups: i32) -> Option<u64> {
        bytes(32, &[whole(groups), whole(2)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(groups: i32) -> Option<u64> {
        bytes(32, &[whole(groups)])
    }

    /// So many bytes `order` has; none if the numbers make no size.
    pub fn order_bytes(groups: i32) -> Option<u64> {
        bytes(32, &[whole(groups)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("groups", &[self.groups], 1..=24)?;
        range("asks", &[self.asks], 1..=192)?;
        range("level", &[self.level], 0..=2)?;
        range("pitch", &[self.pitch], 16..=1048576)?;
        self.ranges.takes("ranges", Self::ranges_bytes(self.groups), 4)?;
        self.ask.takes("ask", Self::ask_bytes(self.asks), 4)?;
        self.best.takes("best", Self::best_bytes(self.asks), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(self.rows), 4)?;
        self.where_at.takes("where_at", Self::where_at_bytes(self.rows), 4)?;
        self.target.takes("target", Self::target_bytes(self.rows), 16)?;
        self.last.map_or(Ok(()), |spot| spot.takes("last", Self::last_bytes(self.groups), 4))?;
        self.hidden.map_or(Ok(()), |spot| spot.takes("hidden", Self::hidden_bytes(self.groups), 16))?;
        self.word.takes("word", Self::word_bytes(self.groups), 4)?;
        self.previous.takes("previous", Self::previous_bytes(self.groups), 16)?;
        self.positions.takes("positions", Self::positions_bytes(self.groups), 4)?;
        self.places.takes("places", Self::places_bytes(self.groups), 4)?;
        self.order.takes("order", Self::order_bytes(self.groups), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "ranges", self.ranges.first(Self::ranges_bytes(self.groups)))),
            Some((Use::In, "ask", self.ask.first(Self::ask_bytes(self.asks)))),
            Some((Use::In, "best", self.best.first(Self::best_bytes(self.asks)))),
            Some((Use::In, "tokens", self.tokens.first(Self::tokens_bytes(self.rows)))),
            Some((Use::In, "where_at", self.where_at.first(Self::where_at_bytes(self.rows)))),
            Some((Use::In, "target", self.target.first(Self::target_bytes(self.rows)))),
            self.last.map(|spot| (Use::In, "last", spot.first(Self::last_bytes(self.groups)))),
            self.hidden.map(|spot| (Use::In, "hidden", spot.first(Self::hidden_bytes(self.groups)))),
            Some((Use::Out, "word", self.word.first(Self::word_bytes(self.groups)))),
            Some((Use::Out, "previous", self.previous.first(Self::previous_bytes(self.groups)))),
            Some((Use::Out, "positions", self.positions.first(Self::positions_bytes(self.groups)))),
            Some((Use::Out, "places", self.places.first(Self::places_bytes(self.groups)))),
            Some((Use::Out, "order", self.order.first(Self::order_bytes(self.groups)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBranch> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBranch {
            rows: self.rows,
            groups: self.groups,
            asks: self.asks,
            level: self.level,
            pitch: self.pitch,
            ranges: ground.address(self.ranges)?,
            ask: ground.address(self.ask)?,
            best: ground.address(self.best)?,
            tokens: ground.address(self.tokens)?,
            where_at: ground.address(self.where_at)?,
            target: ground.address(self.target)?,
            last: self.last.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: self.hidden.map_or(Ok(0), |spot| ground.address(spot))?,
            word: ground.address(self.word)?,
            previous: ground.address(self.previous)?,
            positions: ground.address(self.positions)?,
            places: ground.address(self.places)?,
            order: ground.address(self.order)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.branch)(&raw, queue) }, of.why)
    }
}

/// One MTP residual addition with optional routed output
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Residual {
    /// 1..=24
    pub rows: i32,
    /// read and written: half [rows][3072], at a multiple of 16
    pub x: Spot,
    /// read: half [rows][3072], at a multiple of 16
    pub update: Spot,
    /// read: half [rows][3072], at a multiple of 16; may be missing
    pub routed: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawResidual {
    rows: i32,
    x: u64,
    update: u64,
    routed: u64,
}
const _: () = assert!(size_of::<RawResidual>() == 32 && std::mem::offset_of!(RawResidual, routed) == 24);

impl Residual {
    pub const NAME: &'static str = "draft_residual";

    /// So many bytes `x` has; none if the numbers make no size.
    pub fn x_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `update` has; none if the numbers make no size.
    pub fn update_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `routed` has; none if the numbers make no size.
    pub fn routed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=24)?;
        self.x.takes("x", Self::x_bytes(self.rows), 16)?;
        self.update.takes("update", Self::update_bytes(self.rows), 16)?;
        self.routed.map_or(Ok(()), |spot| spot.takes("routed", Self::routed_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "x", self.x.first(Self::x_bytes(self.rows)))),
            Some((Use::In, "update", self.update.first(Self::update_bytes(self.rows)))),
            self.routed.map(|spot| (Use::In, "routed", spot.first(Self::routed_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawResidual> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawResidual {
            rows: self.rows,
            x: ground.address(self.x)?,
            update: ground.address(self.update)?,
            routed: self.routed.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.residual)(&raw, queue) }, of.why)
    }
}

/// ACCEPT_TEMP, full vocabulary, longest matching prefix with one target draw
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkVerify {
    /// 1..=16
    pub rows: i32,
    /// -1 disables the reserved draft token
    pub dead: i32,
    /// read: half [rows][129280], at a multiple of 16
    pub logits: Spot,
    /// read: f32 [1], at a multiple of 4. zero greedy, positive sampled
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// work space: i32 [rows][64][2], at a multiple of 4
    pub scratch: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero before and after
    pub arrived: Spot,
    /// written: u64 [rows], at a multiple of 8. all bits set after kept
    pub tokens: Spot,
    /// written: i32 [1], at a multiple of 4
    pub kept: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkVerify {
    rows: i32,
    dead: i32,
    logits: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    drafts: u64,
    scratch: u64,
    arrived: u64,
    tokens: u64,
    kept: u64,
}
const _: () = assert!(size_of::<RawSparkVerify>() == 80 && std::mem::offset_of!(RawSparkVerify, kept) == 72);

impl SparkVerify {
    pub const NAME: &'static str = "draft_spark_verify";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(129280)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(self.rows), 8)?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.rows))),
            (Use::In, "temperature", self.temperature.first(Self::temperature_bytes())),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
            (Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes())),
            (Use::Out, "tokens", self.tokens.first(Self::tokens_bytes(self.rows))),
            (Use::Out, "kept", self.kept.first(Self::kept_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkVerify> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkVerify {
            rows: self.rows,
            dead: self.dead,
            logits: ground.address(self.logits)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            drafts: ground.address(self.drafts)?,
            scratch: ground.address(self.scratch)?,
            arrived: ground.address(self.arrived)?,
            tokens: ground.address(self.tokens)?,
            kept: ground.address(self.kept)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_verify)(&raw, queue) }, of.why)
    }
}

/// ACCEPT_TEMP, four ranks, longest matching prefix with one target draw
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkVerifyFour {
    /// 1..=16
    pub rows: i32,
    /// -1 disables the reserved draft token
    pub dead: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [1040], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [1040], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [1040], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [1040], at a multiple of 16
    pub box3: Spot,
    /// read: half [rows][32320], at a multiple of 16
    pub logits: Spot,
    /// read: f32 [1], at a multiple of 4. zero greedy, positive sampled
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// work space: i32 [rows][16][2], at a multiple of 4
    pub scratch: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero before and after
    pub arrived: Spot,
    /// written: u64 [rows], at a multiple of 8. all bits set after kept
    pub tokens: Spot,
    /// written: i32 [1], at a multiple of 4
    pub kept: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkVerifyFour {
    rows: i32,
    dead: i32,
    rank: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    logits: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    drafts: u64,
    scratch: u64,
    arrived: u64,
    tokens: u64,
    kept: u64,
}
const _: () = assert!(size_of::<RawSparkVerifyFour>() == 120 && std::mem::offset_of!(RawSparkVerifyFour, kept) == 112);

impl SparkVerifyFour {
    pub const NAME: &'static str = "draft_spark_verify_four";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32320)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("rank", &[self.rank], 0..=3)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(self.rows), 8)?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes())),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes())),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes())),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes())),
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.rows))),
            (Use::In, "temperature", self.temperature.first(Self::temperature_bytes())),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
            (Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes())),
            (Use::Out, "tokens", self.tokens.first(Self::tokens_bytes(self.rows))),
            (Use::Out, "kept", self.kept.first(Self::kept_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkVerifyFour> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkVerifyFour {
            rows: self.rows,
            dead: self.dead,
            rank: self.rank,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            logits: ground.address(self.logits)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            drafts: ground.address(self.drafts)?,
            scratch: ground.address(self.scratch)?,
            arrived: ground.address(self.arrived)?,
            tokens: ground.address(self.tokens)?,
            kept: ground.address(self.kept)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_verify_four)(&raw, queue) }, of.why)
    }
}

/// Five draft rows, all latent projections, attention and both output products
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkAttend {
    /// 1..=1048576
    pub block: i32,
    /// 1..=1048576
    pub pages: i32,
    /// read: u8 [40][320][32][16], at a multiple of 16
    pub qa: Spot,
    /// read: u8 [40][160], at a multiple of 16
    pub qa_scale: Spot,
    /// read: u8 [16][320][32][16], at a multiple of 16
    pub kv: Spot,
    /// read: u8 [16][160], at a multiple of 16
    pub kv_scale: Spot,
    /// read: u8 [256][80][32][16], at a multiple of 16
    pub qb: Spot,
    /// read: u8 [256][40], at a multiple of 16
    pub qb_scale: Spot,
    /// read: u8 [32][256][32][16], at a multiple of 16
    pub oa0: Spot,
    /// read: u8 [32][128], at a multiple of 16
    pub oa0_scale: Spot,
    /// read: u8 [32][256][32][16], at a multiple of 16
    pub oa1: Spot,
    /// read: u8 [32][128], at a multiple of 16
    pub oa1_scale: Spot,
    /// read: u8 [160][128][32][16], at a multiple of 16
    pub ob: Spot,
    /// read: u8 [160][64], at a multiple of 16
    pub ob_scale: Spot,
    /// read: half [5][5120], at a multiple of 16
    pub input: Spot,
    /// read: f32 [1280], at a multiple of 4
    pub qnorm: Spot,
    /// read: f32 [512], at a multiple of 4
    pub knorm: Spot,
    /// read: u64 [5], at a multiple of 8. consecutive
    pub positions: Spot,
    /// read: u64 [5], at a multiple of 8
    pub slots: Spot,
    /// read: f32 [5][64], at a multiple of 4. 32 cosines, then 32 sines per absolute position
    pub angles: Spot,
    /// read and written: half [pages][block][512], at a multiple of 16. reads the 128 places before the rows, leaves the rows' own keys at theirs: of those only the drafter's next guesses take anything
    pub cache: Spot,
    /// read: i32 [up(1048576, block) / block], at a multiple of 4. indexed by absolute block, entries -1 or <pages
    pub table: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// work space: half [5][1280], at a multiple of 16
    pub low: Spot,
    /// work space: half [5][512], at a multiple of 16
    pub raw: Spot,
    /// work space: half [5][512], at a multiple of 16
    pub keys: Spot,
    /// work space: half [5][8192], at a multiple of 16
    pub query: Spot,
    /// work space: half [5][8192], at a multiple of 16
    pub seen: Spot,
    /// work space: half [5][2048], at a multiple of 16
    pub mid: Spot,
    /// work space: f32 [5][64], at a multiple of 4
    pub turn: Spot,
    /// work space: f32 [5][16][4][160], at a multiple of 4
    pub scores: Spot,
    /// read and written: u32 [1], at a multiple of 4. initially zero, increments by 320
    pub arrived: Spot,
    /// written: half [5][5120], at a multiple of 16
    pub output: Spot,
    /// 0..=5
    pub late: i32,
    /// read: f32 [5][80][32], at a multiple of 16; may be missing
    pub sums: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing
    pub half: Option<Spot>,
    /// written: f32 [late][4], at a multiple of 16; may be missing
    pub pre: Option<Spot>,
    /// written: f32 [late][20], at a multiple of 16; may be missing
    pub mix: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkAttend {
    block: i32,
    pages: i32,
    qa: u64,
    qa_scale: u64,
    kv: u64,
    kv_scale: u64,
    qb: u64,
    qb_scale: u64,
    oa0: u64,
    oa0_scale: u64,
    oa1: u64,
    oa1_scale: u64,
    ob: u64,
    ob_scale: u64,
    input: u64,
    qnorm: u64,
    knorm: u64,
    positions: u64,
    slots: u64,
    angles: u64,
    cache: u64,
    table: u64,
    sink: u64,
    low: u64,
    raw: u64,
    keys: u64,
    query: u64,
    seen: u64,
    mid: u64,
    turn: u64,
    scores: u64,
    arrived: u64,
    output: u64,
    late: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawSparkAttend>() == 296 && std::mem::offset_of!(RawSparkAttend, mix) == 288);

impl SparkAttend {
    pub const NAME: &'static str = "draft_spark_attend";

    /// So many bytes `qa` has; none if the numbers make no size.
    pub fn qa_bytes() -> Option<u64> {
        bytes(8, &[whole(40), whole(320), whole(32), whole(16)])
    }

    /// So many bytes `qa_scale` has; none if the numbers make no size.
    pub fn qa_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(40), whole(160)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes() -> Option<u64> {
        bytes(8, &[whole(16), whole(320), whole(32), whole(16)])
    }

    /// So many bytes `kv_scale` has; none if the numbers make no size.
    pub fn kv_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(16), whole(160)])
    }

    /// So many bytes `qb` has; none if the numbers make no size.
    pub fn qb_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(80), whole(32), whole(16)])
    }

    /// So many bytes `qb_scale` has; none if the numbers make no size.
    pub fn qb_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(40)])
    }

    /// So many bytes `oa0` has; none if the numbers make no size.
    pub fn oa0_bytes() -> Option<u64> {
        bytes(8, &[whole(32), whole(256), whole(32), whole(16)])
    }

    /// So many bytes `oa0_scale` has; none if the numbers make no size.
    pub fn oa0_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(32), whole(128)])
    }

    /// So many bytes `oa1` has; none if the numbers make no size.
    pub fn oa1_bytes() -> Option<u64> {
        bytes(8, &[whole(32), whole(256), whole(32), whole(16)])
    }

    /// So many bytes `oa1_scale` has; none if the numbers make no size.
    pub fn oa1_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(32), whole(128)])
    }

    /// So many bytes `ob` has; none if the numbers make no size.
    pub fn ob_bytes() -> Option<u64> {
        bytes(8, &[whole(160), whole(128), whole(32), whole(16)])
    }

    /// So many bytes `ob_scale` has; none if the numbers make no size.
    pub fn ob_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(160), whole(64)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(5120)])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(32, &[whole(1280)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `slots` has; none if the numbers make no size.
    pub fn slots_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(64)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(pages: i32, block: i32) -> Option<u64> {
        bytes(16, &[whole(pages), whole(block), whole(512)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(block: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(1048576), whole(block)), whole(block))])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(1280)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(512)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(512)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(8192)])
    }

    /// So many bytes `seen` has; none if the numbers make no size.
    pub fn seen_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(8192)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(2048)])
    }

    /// So many bytes `turn` has; none if the numbers make no size.
    pub fn turn_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(64)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(16), whole(4), whole(160)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("block", &[self.block], 1..=1048576)?;
        range("pages", &[self.pages], 1..=1048576)?;
        self.qa.takes("qa", Self::qa_bytes(), 16)?;
        self.qa_scale.takes("qa_scale", Self::qa_scale_bytes(), 16)?;
        self.kv.takes("kv", Self::kv_bytes(), 16)?;
        self.kv_scale.takes("kv_scale", Self::kv_scale_bytes(), 16)?;
        self.qb.takes("qb", Self::qb_bytes(), 16)?;
        self.qb_scale.takes("qb_scale", Self::qb_scale_bytes(), 16)?;
        self.oa0.takes("oa0", Self::oa0_bytes(), 16)?;
        self.oa0_scale.takes("oa0_scale", Self::oa0_scale_bytes(), 16)?;
        self.oa1.takes("oa1", Self::oa1_bytes(), 16)?;
        self.oa1_scale.takes("oa1_scale", Self::oa1_scale_bytes(), 16)?;
        self.ob.takes("ob", Self::ob_bytes(), 16)?;
        self.ob_scale.takes("ob_scale", Self::ob_scale_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 4)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 4)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.slots.takes("slots", Self::slots_bytes(), 8)?;
        self.angles.takes("angles", Self::angles_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.pages, self.block), 16)?;
        self.table.takes("table", Self::table_bytes(self.block), 4)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        self.keys.takes("keys", Self::keys_bytes(), 16)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.seen.takes("seen", Self::seen_bytes(), 16)?;
        self.mid.takes("mid", Self::mid_bytes(), 16)?;
        self.turn.takes("turn", Self::turn_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        range("late", &[self.late], 0..=5)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(), 16))?;
        self.half.map_or(Ok(()), |spot| spot.takes("half", Self::half_bytes(), 256))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.late), 16))?;
        self.mix.map_or(Ok(()), |spot| spot.takes("mix", Self::mix_bytes(self.late), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "qa", self.qa.first(Self::qa_bytes()))),
            Some((Use::In, "qa_scale", self.qa_scale.first(Self::qa_scale_bytes()))),
            Some((Use::In, "kv", self.kv.first(Self::kv_bytes()))),
            Some((Use::In, "kv_scale", self.kv_scale.first(Self::kv_scale_bytes()))),
            Some((Use::In, "qb", self.qb.first(Self::qb_bytes()))),
            Some((Use::In, "qb_scale", self.qb_scale.first(Self::qb_scale_bytes()))),
            Some((Use::In, "oa0", self.oa0.first(Self::oa0_bytes()))),
            Some((Use::In, "oa0_scale", self.oa0_scale.first(Self::oa0_scale_bytes()))),
            Some((Use::In, "oa1", self.oa1.first(Self::oa1_bytes()))),
            Some((Use::In, "oa1_scale", self.oa1_scale.first(Self::oa1_scale_bytes()))),
            Some((Use::In, "ob", self.ob.first(Self::ob_bytes()))),
            Some((Use::In, "ob_scale", self.ob_scale.first(Self::ob_scale_bytes()))),
            Some((Use::In, "input", self.input.first(Self::input_bytes()))),
            Some((Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes()))),
            Some((Use::In, "knorm", self.knorm.first(Self::knorm_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "slots", self.slots.first(Self::slots_bytes()))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes()))),
            Some((Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.pages, self.block)))),
            Some((Use::In, "table", self.table.first(Self::table_bytes(self.block)))),
            Some((Use::In, "sink", self.sink.first(Self::sink_bytes()))),
            Some((Use::Work, "low", self.low.first(Self::low_bytes()))),
            Some((Use::Work, "raw", self.raw.first(Self::raw_bytes()))),
            Some((Use::Work, "keys", self.keys.first(Self::keys_bytes()))),
            Some((Use::Work, "query", self.query.first(Self::query_bytes()))),
            Some((Use::Work, "seen", self.seen.first(Self::seen_bytes()))),
            Some((Use::Work, "mid", self.mid.first(Self::mid_bytes()))),
            Some((Use::Work, "turn", self.turn.first(Self::turn_bytes()))),
            Some((Use::Work, "scores", self.scores.first(Self::scores_bytes()))),
            Some((Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes()))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes()))),
            self.sums.map(|spot| (Use::In, "sums", spot.first(Self::sums_bytes()))),
            self.half.map(|spot| (Use::In, "half", spot.first(Self::half_bytes()))),
            self.pre.map(|spot| (Use::Out, "pre", spot.first(Self::pre_bytes(self.late)))),
            self.mix.map(|spot| (Use::Out, "mix", spot.first(Self::mix_bytes(self.late)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkAttend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkAttend {
            block: self.block,
            pages: self.pages,
            qa: ground.address(self.qa)?,
            qa_scale: ground.address(self.qa_scale)?,
            kv: ground.address(self.kv)?,
            kv_scale: ground.address(self.kv_scale)?,
            qb: ground.address(self.qb)?,
            qb_scale: ground.address(self.qb_scale)?,
            oa0: ground.address(self.oa0)?,
            oa0_scale: ground.address(self.oa0_scale)?,
            oa1: ground.address(self.oa1)?,
            oa1_scale: ground.address(self.oa1_scale)?,
            ob: ground.address(self.ob)?,
            ob_scale: ground.address(self.ob_scale)?,
            input: ground.address(self.input)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            positions: ground.address(self.positions)?,
            slots: ground.address(self.slots)?,
            angles: ground.address(self.angles)?,
            cache: ground.address(self.cache)?,
            table: ground.address(self.table)?,
            sink: ground.address(self.sink)?,
            low: ground.address(self.low)?,
            raw: ground.address(self.raw)?,
            keys: ground.address(self.keys)?,
            query: ground.address(self.query)?,
            seen: ground.address(self.seen)?,
            mid: ground.address(self.mid)?,
            turn: ground.address(self.turn)?,
            scores: ground.address(self.scores)?,
            arrived: ground.address(self.arrived)?,
            output: ground.address(self.output)?,
            late: self.late,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            half: self.half.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: self.mix.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_attend)(&raw, queue) }, of.why)
    }
}

/// Two to four chats (10, 15, or 20 draft rows) in one cooperative launch, reading the five attention matrices once
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkAttendMany {
    /// 2..=4
    pub chats: i32,
    /// 1..=1048576
    pub block: i32,
    /// 1..=1048576
    pub pages: i32,
    /// read: u8 [40][320][32][16], at a multiple of 16
    pub qa: Spot,
    /// read: u8 [40][160], at a multiple of 16
    pub qa_scale: Spot,
    /// read: u8 [16][320][32][16], at a multiple of 16
    pub kv: Spot,
    /// read: u8 [16][160], at a multiple of 16
    pub kv_scale: Spot,
    /// read: u8 [256][80][32][16], at a multiple of 16
    pub qb: Spot,
    /// read: u8 [256][40], at a multiple of 16
    pub qb_scale: Spot,
    /// read: u8 [32][256][32][16], at a multiple of 16
    pub oa0: Spot,
    /// read: u8 [32][128], at a multiple of 16
    pub oa0_scale: Spot,
    /// read: u8 [32][256][32][16], at a multiple of 16
    pub oa1: Spot,
    /// read: u8 [32][128], at a multiple of 16
    pub oa1_scale: Spot,
    /// read: u8 [160][128][32][16], at a multiple of 16
    pub ob: Spot,
    /// read: u8 [160][64], at a multiple of 16
    pub ob_scale: Spot,
    /// read: half [chats * 5][5120], at a multiple of 16
    pub input: Spot,
    /// read: f32 [1280], at a multiple of 4
    pub qnorm: Spot,
    /// read: f32 [512], at a multiple of 4
    pub knorm: Spot,
    /// read: u64 [5], at a multiple of 8
    pub positions0: Spot,
    /// read: u64 [5], at a multiple of 8
    pub positions1: Spot,
    /// read: u64 [5], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// read: u64 [5], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// read: u64 [5], at a multiple of 8
    pub slots0: Spot,
    /// read: u64 [5], at a multiple of 8
    pub slots1: Spot,
    /// read: u64 [5], at a multiple of 8; may be missing
    pub slots2: Option<Spot>,
    /// read: u64 [5], at a multiple of 8; may be missing
    pub slots3: Option<Spot>,
    /// read: f32 [5][64], at a multiple of 4
    pub angles0: Spot,
    /// read: f32 [5][64], at a multiple of 4
    pub angles1: Spot,
    /// read: f32 [5][64], at a multiple of 4; may be missing
    pub angles2: Option<Spot>,
    /// read: f32 [5][64], at a multiple of 4; may be missing
    pub angles3: Option<Spot>,
    /// read and written: half [pages][block][512], at a multiple of 16
    pub cache0: Spot,
    /// read and written: half [pages][block][512], at a multiple of 16
    pub cache1: Spot,
    /// read and written: half [pages][block][512], at a multiple of 16; may be missing
    pub cache2: Option<Spot>,
    /// read and written: half [pages][block][512], at a multiple of 16; may be missing
    pub cache3: Option<Spot>,
    /// read: i32 [up(1048576, block) / block], at a multiple of 4
    pub table0: Spot,
    /// read: i32 [up(1048576, block) / block], at a multiple of 4
    pub table1: Spot,
    /// read: i32 [up(1048576, block) / block], at a multiple of 4; may be missing
    pub table2: Option<Spot>,
    /// read: i32 [up(1048576, block) / block], at a multiple of 4; may be missing
    pub table3: Option<Spot>,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// work space: half [chats * 5][1280], at a multiple of 16
    pub low: Spot,
    /// work space: half [chats * 5][512], at a multiple of 16
    pub raw: Spot,
    /// work space: half [chats * 5][512], at a multiple of 16
    pub keys: Spot,
    /// work space: half [chats * 5][8192], at a multiple of 16
    pub query: Spot,
    /// work space: half [chats * 5][8192], at a multiple of 16
    pub seen: Spot,
    /// work space: half [chats * 5][2048], at a multiple of 16
    pub mid: Spot,
    /// work space: f32 [chats * 5][64], at a multiple of 4
    pub turn: Spot,
    /// work space: f32 [chats * 5][16][4][160], at a multiple of 4
    pub scores: Spot,
    /// read and written: u32 [1], at a multiple of 4
    pub arrived: Spot,
    /// written: half [chats * 5][5120], at a multiple of 16
    pub output: Spot,
    /// 0..=20
    pub late: i32,
    /// read: f32 [chats * 5][80][32], at a multiple of 16; may be missing
    pub sums: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing
    pub half: Option<Spot>,
    /// written: f32 [late][4], at a multiple of 16; may be missing
    pub pre: Option<Spot>,
    /// written: f32 [late][20], at a multiple of 16; may be missing
    pub mix: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkAttendMany {
    chats: i32,
    block: i32,
    pages: i32,
    qa: u64,
    qa_scale: u64,
    kv: u64,
    kv_scale: u64,
    qb: u64,
    qb_scale: u64,
    oa0: u64,
    oa0_scale: u64,
    oa1: u64,
    oa1_scale: u64,
    ob: u64,
    ob_scale: u64,
    input: u64,
    qnorm: u64,
    knorm: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    slots0: u64,
    slots1: u64,
    slots2: u64,
    slots3: u64,
    angles0: u64,
    angles1: u64,
    angles2: u64,
    angles3: u64,
    cache0: u64,
    cache1: u64,
    cache2: u64,
    cache3: u64,
    table0: u64,
    table1: u64,
    table2: u64,
    table3: u64,
    sink: u64,
    low: u64,
    raw: u64,
    keys: u64,
    query: u64,
    seen: u64,
    mid: u64,
    turn: u64,
    scores: u64,
    arrived: u64,
    output: u64,
    late: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawSparkAttendMany>() == 424 && std::mem::offset_of!(RawSparkAttendMany, mix) == 416);

impl SparkAttendMany {
    pub const NAME: &'static str = "draft_spark_attend_many";

    /// So many bytes `qa` has; none if the numbers make no size.
    pub fn qa_bytes() -> Option<u64> {
        bytes(8, &[whole(40), whole(320), whole(32), whole(16)])
    }

    /// So many bytes `qa_scale` has; none if the numbers make no size.
    pub fn qa_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(40), whole(160)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes() -> Option<u64> {
        bytes(8, &[whole(16), whole(320), whole(32), whole(16)])
    }

    /// So many bytes `kv_scale` has; none if the numbers make no size.
    pub fn kv_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(16), whole(160)])
    }

    /// So many bytes `qb` has; none if the numbers make no size.
    pub fn qb_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(80), whole(32), whole(16)])
    }

    /// So many bytes `qb_scale` has; none if the numbers make no size.
    pub fn qb_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(256), whole(40)])
    }

    /// So many bytes `oa0` has; none if the numbers make no size.
    pub fn oa0_bytes() -> Option<u64> {
        bytes(8, &[whole(32), whole(256), whole(32), whole(16)])
    }

    /// So many bytes `oa0_scale` has; none if the numbers make no size.
    pub fn oa0_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(32), whole(128)])
    }

    /// So many bytes `oa1` has; none if the numbers make no size.
    pub fn oa1_bytes() -> Option<u64> {
        bytes(8, &[whole(32), whole(256), whole(32), whole(16)])
    }

    /// So many bytes `oa1_scale` has; none if the numbers make no size.
    pub fn oa1_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(32), whole(128)])
    }

    /// So many bytes `ob` has; none if the numbers make no size.
    pub fn ob_bytes() -> Option<u64> {
        bytes(8, &[whole(160), whole(128), whole(32), whole(16)])
    }

    /// So many bytes `ob_scale` has; none if the numbers make no size.
    pub fn ob_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(160), whole(64)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(5)), whole(5120)])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(32, &[whole(1280)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `positions2` has; none if the numbers make no size.
    pub fn positions2_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `positions3` has; none if the numbers make no size.
    pub fn positions3_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `slots0` has; none if the numbers make no size.
    pub fn slots0_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `slots1` has; none if the numbers make no size.
    pub fn slots1_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `slots2` has; none if the numbers make no size.
    pub fn slots2_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `slots3` has; none if the numbers make no size.
    pub fn slots3_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `angles0` has; none if the numbers make no size.
    pub fn angles0_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(64)])
    }

    /// So many bytes `angles1` has; none if the numbers make no size.
    pub fn angles1_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(64)])
    }

    /// So many bytes `angles2` has; none if the numbers make no size.
    pub fn angles2_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(64)])
    }

    /// So many bytes `angles3` has; none if the numbers make no size.
    pub fn angles3_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(64)])
    }

    /// So many bytes `cache0` has; none if the numbers make no size.
    pub fn cache0_bytes(pages: i32, block: i32) -> Option<u64> {
        bytes(16, &[whole(pages), whole(block), whole(512)])
    }

    /// So many bytes `cache1` has; none if the numbers make no size.
    pub fn cache1_bytes(pages: i32, block: i32) -> Option<u64> {
        bytes(16, &[whole(pages), whole(block), whole(512)])
    }

    /// So many bytes `cache2` has; none if the numbers make no size.
    pub fn cache2_bytes(pages: i32, block: i32) -> Option<u64> {
        bytes(16, &[whole(pages), whole(block), whole(512)])
    }

    /// So many bytes `cache3` has; none if the numbers make no size.
    pub fn cache3_bytes(pages: i32, block: i32) -> Option<u64> {
        bytes(16, &[whole(pages), whole(block), whole(512)])
    }

    /// So many bytes `table0` has; none if the numbers make no size.
    pub fn table0_bytes(block: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(1048576), whole(block)), whole(block))])
    }

    /// So many bytes `table1` has; none if the numbers make no size.
    pub fn table1_bytes(block: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(1048576), whole(block)), whole(block))])
    }

    /// So many bytes `table2` has; none if the numbers make no size.
    pub fn table2_bytes(block: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(1048576), whole(block)), whole(block))])
    }

    /// So many bytes `table3` has; none if the numbers make no size.
    pub fn table3_bytes(block: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(1048576), whole(block)), whole(block))])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(5)), whole(1280)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(5)), whole(512)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(5)), whole(512)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(5)), whole(8192)])
    }

    /// So many bytes `seen` has; none if the numbers make no size.
    pub fn seen_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(5)), whole(8192)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(5)), whole(2048)])
    }

    /// So many bytes `turn` has; none if the numbers make no size.
    pub fn turn_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(5)), whole(64)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(5)), whole(16), whole(4), whole(160)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(5)), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(5)), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 2..=4)?;
        range("block", &[self.block], 1..=1048576)?;
        range("pages", &[self.pages], 1..=1048576)?;
        self.qa.takes("qa", Self::qa_bytes(), 16)?;
        self.qa_scale.takes("qa_scale", Self::qa_scale_bytes(), 16)?;
        self.kv.takes("kv", Self::kv_bytes(), 16)?;
        self.kv_scale.takes("kv_scale", Self::kv_scale_bytes(), 16)?;
        self.qb.takes("qb", Self::qb_bytes(), 16)?;
        self.qb_scale.takes("qb_scale", Self::qb_scale_bytes(), 16)?;
        self.oa0.takes("oa0", Self::oa0_bytes(), 16)?;
        self.oa0_scale.takes("oa0_scale", Self::oa0_scale_bytes(), 16)?;
        self.oa1.takes("oa1", Self::oa1_bytes(), 16)?;
        self.oa1_scale.takes("oa1_scale", Self::oa1_scale_bytes(), 16)?;
        self.ob.takes("ob", Self::ob_bytes(), 16)?;
        self.ob_scale.takes("ob_scale", Self::ob_scale_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(self.chats), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 4)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 4)?;
        self.positions0.takes("positions0", Self::positions0_bytes(), 8)?;
        self.positions1.takes("positions1", Self::positions1_bytes(), 8)?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(), 8))?;
        self.slots0.takes("slots0", Self::slots0_bytes(), 8)?;
        self.slots1.takes("slots1", Self::slots1_bytes(), 8)?;
        self.slots2.map_or(Ok(()), |spot| spot.takes("slots2", Self::slots2_bytes(), 8))?;
        self.slots3.map_or(Ok(()), |spot| spot.takes("slots3", Self::slots3_bytes(), 8))?;
        self.angles0.takes("angles0", Self::angles0_bytes(), 4)?;
        self.angles1.takes("angles1", Self::angles1_bytes(), 4)?;
        self.angles2.map_or(Ok(()), |spot| spot.takes("angles2", Self::angles2_bytes(), 4))?;
        self.angles3.map_or(Ok(()), |spot| spot.takes("angles3", Self::angles3_bytes(), 4))?;
        self.cache0.takes("cache0", Self::cache0_bytes(self.pages, self.block), 16)?;
        self.cache1.takes("cache1", Self::cache1_bytes(self.pages, self.block), 16)?;
        self.cache2.map_or(Ok(()), |spot| spot.takes("cache2", Self::cache2_bytes(self.pages, self.block), 16))?;
        self.cache3.map_or(Ok(()), |spot| spot.takes("cache3", Self::cache3_bytes(self.pages, self.block), 16))?;
        self.table0.takes("table0", Self::table0_bytes(self.block), 4)?;
        self.table1.takes("table1", Self::table1_bytes(self.block), 4)?;
        self.table2.map_or(Ok(()), |spot| spot.takes("table2", Self::table2_bytes(self.block), 4))?;
        self.table3.map_or(Ok(()), |spot| spot.takes("table3", Self::table3_bytes(self.block), 4))?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.low.takes("low", Self::low_bytes(self.chats), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.chats), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.chats), 16)?;
        self.query.takes("query", Self::query_bytes(self.chats), 16)?;
        self.seen.takes("seen", Self::seen_bytes(self.chats), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.chats), 16)?;
        self.turn.takes("turn", Self::turn_bytes(self.chats), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.chats), 4)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.output.takes("output", Self::output_bytes(self.chats), 16)?;
        range("late", &[self.late], 0..=20)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(self.chats), 16))?;
        self.half.map_or(Ok(()), |spot| spot.takes("half", Self::half_bytes(), 256))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.late), 16))?;
        self.mix.map_or(Ok(()), |spot| spot.takes("mix", Self::mix_bytes(self.late), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "qa", self.qa.first(Self::qa_bytes()))),
            Some((Use::In, "qa_scale", self.qa_scale.first(Self::qa_scale_bytes()))),
            Some((Use::In, "kv", self.kv.first(Self::kv_bytes()))),
            Some((Use::In, "kv_scale", self.kv_scale.first(Self::kv_scale_bytes()))),
            Some((Use::In, "qb", self.qb.first(Self::qb_bytes()))),
            Some((Use::In, "qb_scale", self.qb_scale.first(Self::qb_scale_bytes()))),
            Some((Use::In, "oa0", self.oa0.first(Self::oa0_bytes()))),
            Some((Use::In, "oa0_scale", self.oa0_scale.first(Self::oa0_scale_bytes()))),
            Some((Use::In, "oa1", self.oa1.first(Self::oa1_bytes()))),
            Some((Use::In, "oa1_scale", self.oa1_scale.first(Self::oa1_scale_bytes()))),
            Some((Use::In, "ob", self.ob.first(Self::ob_bytes()))),
            Some((Use::In, "ob_scale", self.ob_scale.first(Self::ob_scale_bytes()))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.chats)))),
            Some((Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes()))),
            Some((Use::In, "knorm", self.knorm.first(Self::knorm_bytes()))),
            Some((Use::In, "positions0", self.positions0.first(Self::positions0_bytes()))),
            Some((Use::In, "positions1", self.positions1.first(Self::positions1_bytes()))),
            self.positions2.map(|spot| (Use::In, "positions2", spot.first(Self::positions2_bytes()))),
            self.positions3.map(|spot| (Use::In, "positions3", spot.first(Self::positions3_bytes()))),
            Some((Use::In, "slots0", self.slots0.first(Self::slots0_bytes()))),
            Some((Use::In, "slots1", self.slots1.first(Self::slots1_bytes()))),
            self.slots2.map(|spot| (Use::In, "slots2", spot.first(Self::slots2_bytes()))),
            self.slots3.map(|spot| (Use::In, "slots3", spot.first(Self::slots3_bytes()))),
            Some((Use::In, "angles0", self.angles0.first(Self::angles0_bytes()))),
            Some((Use::In, "angles1", self.angles1.first(Self::angles1_bytes()))),
            self.angles2.map(|spot| (Use::In, "angles2", spot.first(Self::angles2_bytes()))),
            self.angles3.map(|spot| (Use::In, "angles3", spot.first(Self::angles3_bytes()))),
            Some((Use::InOut, "cache0", self.cache0.first(Self::cache0_bytes(self.pages, self.block)))),
            Some((Use::InOut, "cache1", self.cache1.first(Self::cache1_bytes(self.pages, self.block)))),
            self.cache2.map(|spot| (Use::InOut, "cache2", spot.first(Self::cache2_bytes(self.pages, self.block)))),
            self.cache3.map(|spot| (Use::InOut, "cache3", spot.first(Self::cache3_bytes(self.pages, self.block)))),
            Some((Use::In, "table0", self.table0.first(Self::table0_bytes(self.block)))),
            Some((Use::In, "table1", self.table1.first(Self::table1_bytes(self.block)))),
            self.table2.map(|spot| (Use::In, "table2", spot.first(Self::table2_bytes(self.block)))),
            self.table3.map(|spot| (Use::In, "table3", spot.first(Self::table3_bytes(self.block)))),
            Some((Use::In, "sink", self.sink.first(Self::sink_bytes()))),
            Some((Use::Work, "low", self.low.first(Self::low_bytes(self.chats)))),
            Some((Use::Work, "raw", self.raw.first(Self::raw_bytes(self.chats)))),
            Some((Use::Work, "keys", self.keys.first(Self::keys_bytes(self.chats)))),
            Some((Use::Work, "query", self.query.first(Self::query_bytes(self.chats)))),
            Some((Use::Work, "seen", self.seen.first(Self::seen_bytes(self.chats)))),
            Some((Use::Work, "mid", self.mid.first(Self::mid_bytes(self.chats)))),
            Some((Use::Work, "turn", self.turn.first(Self::turn_bytes(self.chats)))),
            Some((Use::Work, "scores", self.scores.first(Self::scores_bytes(self.chats)))),
            Some((Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes()))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.chats)))),
            self.sums.map(|spot| (Use::In, "sums", spot.first(Self::sums_bytes(self.chats)))),
            self.half.map(|spot| (Use::In, "half", spot.first(Self::half_bytes()))),
            self.pre.map(|spot| (Use::Out, "pre", spot.first(Self::pre_bytes(self.late)))),
            self.mix.map(|spot| (Use::Out, "mix", spot.first(Self::mix_bytes(self.late)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkAttendMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkAttendMany {
            chats: self.chats,
            block: self.block,
            pages: self.pages,
            qa: ground.address(self.qa)?,
            qa_scale: ground.address(self.qa_scale)?,
            kv: ground.address(self.kv)?,
            kv_scale: ground.address(self.kv_scale)?,
            qb: ground.address(self.qb)?,
            qb_scale: ground.address(self.qb_scale)?,
            oa0: ground.address(self.oa0)?,
            oa0_scale: ground.address(self.oa0_scale)?,
            oa1: ground.address(self.oa1)?,
            oa1_scale: ground.address(self.oa1_scale)?,
            ob: ground.address(self.ob)?,
            ob_scale: ground.address(self.ob_scale)?,
            input: ground.address(self.input)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            positions0: ground.address(self.positions0)?,
            positions1: ground.address(self.positions1)?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            slots0: ground.address(self.slots0)?,
            slots1: ground.address(self.slots1)?,
            slots2: self.slots2.map_or(Ok(0), |spot| ground.address(spot))?,
            slots3: self.slots3.map_or(Ok(0), |spot| ground.address(spot))?,
            angles0: ground.address(self.angles0)?,
            angles1: ground.address(self.angles1)?,
            angles2: self.angles2.map_or(Ok(0), |spot| ground.address(spot))?,
            angles3: self.angles3.map_or(Ok(0), |spot| ground.address(spot))?,
            cache0: ground.address(self.cache0)?,
            cache1: ground.address(self.cache1)?,
            cache2: self.cache2.map_or(Ok(0), |spot| ground.address(spot))?,
            cache3: self.cache3.map_or(Ok(0), |spot| ground.address(spot))?,
            table0: ground.address(self.table0)?,
            table1: ground.address(self.table1)?,
            table2: self.table2.map_or(Ok(0), |spot| ground.address(spot))?,
            table3: self.table3.map_or(Ok(0), |spot| ground.address(spot))?,
            sink: ground.address(self.sink)?,
            low: ground.address(self.low)?,
            raw: ground.address(self.raw)?,
            keys: ground.address(self.keys)?,
            query: ground.address(self.query)?,
            seen: ground.address(self.seen)?,
            mid: ground.address(self.mid)?,
            turn: ground.address(self.turn)?,
            scores: ground.address(self.scores)?,
            arrived: ground.address(self.arrived)?,
            output: ground.address(self.output)?,
            late: self.late,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            half: self.half.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: self.mix.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_attend_many)(&raw, queue) }, of.why)
    }
}

/// Three context caches, contiguous prefix of a prompt or round
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkContext {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub tap0: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub tap1: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub tap2: Spot,
    /// read: i32 [1], at a multiple of 4. committed input count in 0..rows
    pub kept: Spot,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: half [3][3][16][640][32][8], at a multiple of 16
    pub matrix: Spot,
    /// read: f32 [3][512], at a multiple of 4
    pub norm: Spot,
    /// read: f32 [rows][64], at a multiple of 4
    pub angles: Spot,
    /// read and written: half [3][256][512], at a multiple of 16
    pub ring: Spot,
    /// work space: f32 [22][3][3][6][512], at a multiple of 4
    pub sums: Spot,
    /// read and written: i32 [22][3], at a multiple of 4. zero before and after
    pub arrived: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkContext {
    rows: i32,
    tap0: u64,
    tap1: u64,
    tap2: u64,
    kept: u64,
    positions: u64,
    matrix: u64,
    norm: u64,
    angles: u64,
    ring: u64,
    sums: u64,
    arrived: u64,
}
const _: () = assert!(size_of::<RawSparkContext>() == 96 && std::mem::offset_of!(RawSparkContext, arrived) == 88);

impl SparkContext {
    pub const NAME: &'static str = "draft_spark_context";

    /// So many bytes `tap0` has; none if the numbers make no size.
    pub fn tap0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `tap1` has; none if the numbers make no size.
    pub fn tap1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `tap2` has; none if the numbers make no size.
    pub fn tap2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(3), whole(16), whole(640), whole(32), whole(8)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(3), whole(512)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(256), whole(512)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(22), whole(3), whole(3), whole(6), whole(512)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(22), whole(3)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.tap0.takes("tap0", Self::tap0_bytes(self.rows), 16)?;
        self.tap1.takes("tap1", Self::tap1_bytes(self.rows), 16)?;
        self.tap2.takes("tap2", Self::tap2_bytes(self.rows), 16)?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 4)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "tap0", self.tap0.first(Self::tap0_bytes(self.rows))),
            (Use::In, "tap1", self.tap1.first(Self::tap1_bytes(self.rows))),
            (Use::In, "tap2", self.tap2.first(Self::tap2_bytes(self.rows))),
            (Use::In, "kept", self.kept.first(Self::kept_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::InOut, "ring", self.ring.first(Self::ring_bytes())),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes())),
            (Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkContext> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkContext {
            rows: self.rows,
            tap0: ground.address(self.tap0)?,
            tap1: ground.address(self.tap1)?,
            tap2: ground.address(self.tap2)?,
            kept: ground.address(self.kept)?,
            positions: ground.address(self.positions)?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            angles: ground.address(self.angles)?,
            ring: ground.address(self.ring)?,
            sums: ground.address(self.sums)?,
            arrived: ground.address(self.arrived)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_context)(&raw, queue) }, of.why)
    }
}

/// Multi-chat three context caches (2..=4 chats, total rows <= 8) reading the 47.2 MB context matrix once
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkContextMany {
    /// 2..=4
    pub chats: i32,
    /// 2..=8
    pub rows: i32,
    /// 1..=6
    pub rows0: i32,
    /// 1..=6
    pub rows1: i32,
    /// 0..=6
    pub rows2: i32,
    /// 0..=6
    pub rows3: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub tap0: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub tap1: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub tap2: Spot,
    /// read: i32 [1], at a multiple of 4
    pub kept0: Spot,
    /// read: i32 [1], at a multiple of 4
    pub kept1: Spot,
    /// read: i32 [1], at a multiple of 4; may be missing
    pub kept2: Option<Spot>,
    /// read: i32 [1], at a multiple of 4; may be missing
    pub kept3: Option<Spot>,
    /// read: u64 [rows0], at a multiple of 8
    pub positions0: Spot,
    /// read: u64 [rows1], at a multiple of 8
    pub positions1: Spot,
    /// read: u64 [rows2], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// read: u64 [rows3], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// read: half [3][3][16][640][32][8], at a multiple of 16
    pub matrix: Spot,
    /// read: f32 [3][512], at a multiple of 4
    pub norm: Spot,
    /// read: f32 [rows0][64], at a multiple of 4
    pub angles0: Spot,
    /// read: f32 [rows1][64], at a multiple of 4
    pub angles1: Spot,
    /// read: f32 [rows2][64], at a multiple of 4; may be missing
    pub angles2: Option<Spot>,
    /// read: f32 [rows3][64], at a multiple of 4; may be missing
    pub angles3: Option<Spot>,
    /// read and written: half [3][256][512], at a multiple of 16
    pub ring0: Spot,
    /// read and written: half [3][256][512], at a multiple of 16
    pub ring1: Spot,
    /// read and written: half [3][256][512], at a multiple of 16; may be missing
    pub ring2: Option<Spot>,
    /// read and written: half [3][256][512], at a multiple of 16; may be missing
    pub ring3: Option<Spot>,
    /// work space: f32 [3][3][8][512], at a multiple of 4
    pub sums: Spot,
    /// read and written: i32 [3], at a multiple of 4. zero before and after
    pub arrived: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkContextMany {
    chats: i32,
    rows: i32,
    rows0: i32,
    rows1: i32,
    rows2: i32,
    rows3: i32,
    tap0: u64,
    tap1: u64,
    tap2: u64,
    kept0: u64,
    kept1: u64,
    kept2: u64,
    kept3: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    matrix: u64,
    norm: u64,
    angles0: u64,
    angles1: u64,
    angles2: u64,
    angles3: u64,
    ring0: u64,
    ring1: u64,
    ring2: u64,
    ring3: u64,
    sums: u64,
    arrived: u64,
}
const _: () = assert!(size_of::<RawSparkContextMany>() == 208 && std::mem::offset_of!(RawSparkContextMany, arrived) == 200);

impl SparkContextMany {
    pub const NAME: &'static str = "draft_spark_context_many";

    /// So many bytes `tap0` has; none if the numbers make no size.
    pub fn tap0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `tap1` has; none if the numbers make no size.
    pub fn tap1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `tap2` has; none if the numbers make no size.
    pub fn tap2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `kept0` has; none if the numbers make no size.
    pub fn kept0_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `kept1` has; none if the numbers make no size.
    pub fn kept1_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `kept2` has; none if the numbers make no size.
    pub fn kept2_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `kept3` has; none if the numbers make no size.
    pub fn kept3_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes(rows0: i32) -> Option<u64> {
        bytes(64, &[whole(rows0)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes(rows1: i32) -> Option<u64> {
        bytes(64, &[whole(rows1)])
    }

    /// So many bytes `positions2` has; none if the numbers make no size.
    pub fn positions2_bytes(rows2: i32) -> Option<u64> {
        bytes(64, &[whole(rows2)])
    }

    /// So many bytes `positions3` has; none if the numbers make no size.
    pub fn positions3_bytes(rows3: i32) -> Option<u64> {
        bytes(64, &[whole(rows3)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(3), whole(16), whole(640), whole(32), whole(8)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(3), whole(512)])
    }

    /// So many bytes `angles0` has; none if the numbers make no size.
    pub fn angles0_bytes(rows0: i32) -> Option<u64> {
        bytes(32, &[whole(rows0), whole(64)])
    }

    /// So many bytes `angles1` has; none if the numbers make no size.
    pub fn angles1_bytes(rows1: i32) -> Option<u64> {
        bytes(32, &[whole(rows1), whole(64)])
    }

    /// So many bytes `angles2` has; none if the numbers make no size.
    pub fn angles2_bytes(rows2: i32) -> Option<u64> {
        bytes(32, &[whole(rows2), whole(64)])
    }

    /// So many bytes `angles3` has; none if the numbers make no size.
    pub fn angles3_bytes(rows3: i32) -> Option<u64> {
        bytes(32, &[whole(rows3), whole(64)])
    }

    /// So many bytes `ring0` has; none if the numbers make no size.
    pub fn ring0_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(256), whole(512)])
    }

    /// So many bytes `ring1` has; none if the numbers make no size.
    pub fn ring1_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(256), whole(512)])
    }

    /// So many bytes `ring2` has; none if the numbers make no size.
    pub fn ring2_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(256), whole(512)])
    }

    /// So many bytes `ring3` has; none if the numbers make no size.
    pub fn ring3_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(256), whole(512)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(3), whole(3), whole(8), whole(512)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(3)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 2..=4)?;
        range("rows", &[self.rows], 2..=8)?;
        range("rows0", &[self.rows0], 1..=6)?;
        range("rows1", &[self.rows1], 1..=6)?;
        range("rows2", &[self.rows2], 0..=6)?;
        range("rows3", &[self.rows3], 0..=6)?;
        self.tap0.takes("tap0", Self::tap0_bytes(self.rows), 16)?;
        self.tap1.takes("tap1", Self::tap1_bytes(self.rows), 16)?;
        self.tap2.takes("tap2", Self::tap2_bytes(self.rows), 16)?;
        self.kept0.takes("kept0", Self::kept0_bytes(), 4)?;
        self.kept1.takes("kept1", Self::kept1_bytes(), 4)?;
        self.kept2.map_or(Ok(()), |spot| spot.takes("kept2", Self::kept2_bytes(), 4))?;
        self.kept3.map_or(Ok(()), |spot| spot.takes("kept3", Self::kept3_bytes(), 4))?;
        self.positions0.takes("positions0", Self::positions0_bytes(self.rows0), 8)?;
        self.positions1.takes("positions1", Self::positions1_bytes(self.rows1), 8)?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(self.rows2), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(self.rows3), 8))?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.angles0.takes("angles0", Self::angles0_bytes(self.rows0), 4)?;
        self.angles1.takes("angles1", Self::angles1_bytes(self.rows1), 4)?;
        self.angles2.map_or(Ok(()), |spot| spot.takes("angles2", Self::angles2_bytes(self.rows2), 4))?;
        self.angles3.map_or(Ok(()), |spot| spot.takes("angles3", Self::angles3_bytes(self.rows3), 4))?;
        self.ring0.takes("ring0", Self::ring0_bytes(), 16)?;
        self.ring1.takes("ring1", Self::ring1_bytes(), 16)?;
        self.ring2.map_or(Ok(()), |spot| spot.takes("ring2", Self::ring2_bytes(), 16))?;
        self.ring3.map_or(Ok(()), |spot| spot.takes("ring3", Self::ring3_bytes(), 16))?;
        self.sums.takes("sums", Self::sums_bytes(), 4)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "tap0", self.tap0.first(Self::tap0_bytes(self.rows)))),
            Some((Use::In, "tap1", self.tap1.first(Self::tap1_bytes(self.rows)))),
            Some((Use::In, "tap2", self.tap2.first(Self::tap2_bytes(self.rows)))),
            Some((Use::In, "kept0", self.kept0.first(Self::kept0_bytes()))),
            Some((Use::In, "kept1", self.kept1.first(Self::kept1_bytes()))),
            self.kept2.map(|spot| (Use::In, "kept2", spot.first(Self::kept2_bytes()))),
            self.kept3.map(|spot| (Use::In, "kept3", spot.first(Self::kept3_bytes()))),
            Some((Use::In, "positions0", self.positions0.first(Self::positions0_bytes(self.rows0)))),
            Some((Use::In, "positions1", self.positions1.first(Self::positions1_bytes(self.rows1)))),
            self.positions2.map(|spot| (Use::In, "positions2", spot.first(Self::positions2_bytes(self.rows2)))),
            self.positions3.map(|spot| (Use::In, "positions3", spot.first(Self::positions3_bytes(self.rows3)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "angles0", self.angles0.first(Self::angles0_bytes(self.rows0)))),
            Some((Use::In, "angles1", self.angles1.first(Self::angles1_bytes(self.rows1)))),
            self.angles2.map(|spot| (Use::In, "angles2", spot.first(Self::angles2_bytes(self.rows2)))),
            self.angles3.map(|spot| (Use::In, "angles3", spot.first(Self::angles3_bytes(self.rows3)))),
            Some((Use::InOut, "ring0", self.ring0.first(Self::ring0_bytes()))),
            Some((Use::InOut, "ring1", self.ring1.first(Self::ring1_bytes()))),
            self.ring2.map(|spot| (Use::InOut, "ring2", spot.first(Self::ring2_bytes()))),
            self.ring3.map(|spot| (Use::InOut, "ring3", spot.first(Self::ring3_bytes()))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes()))),
            Some((Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkContextMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkContextMany {
            chats: self.chats,
            rows: self.rows,
            rows0: self.rows0,
            rows1: self.rows1,
            rows2: self.rows2,
            rows3: self.rows3,
            tap0: ground.address(self.tap0)?,
            tap1: ground.address(self.tap1)?,
            tap2: ground.address(self.tap2)?,
            kept0: ground.address(self.kept0)?,
            kept1: ground.address(self.kept1)?,
            kept2: self.kept2.map_or(Ok(0), |spot| ground.address(spot))?,
            kept3: self.kept3.map_or(Ok(0), |spot| ground.address(spot))?,
            positions0: ground.address(self.positions0)?,
            positions1: ground.address(self.positions1)?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            angles0: ground.address(self.angles0)?,
            angles1: ground.address(self.angles1)?,
            angles2: self.angles2.map_or(Ok(0), |spot| ground.address(spot))?,
            angles3: self.angles3.map_or(Ok(0), |spot| ground.address(spot))?,
            ring0: ground.address(self.ring0)?,
            ring1: ground.address(self.ring1)?,
            ring2: self.ring2.map_or(Ok(0), |spot| ground.address(spot))?,
            ring3: self.ring3.map_or(Ok(0), |spot| ground.address(spot))?,
            sums: ground.address(self.sums)?,
            arrived: ground.address(self.arrived)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_context_many)(&raw, queue) }, of.why)
    }
}

/// Final RMS and optional hidden part of confidence
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkHead {
    /// 1..=16
    pub rows: i32,
    /// read: f32 [rows][5120], at a multiple of 4
    pub input: Spot,
    /// read: f32 [5120], at a multiple of 4
    pub norm: Spot,
    /// read: f32 [5120], at a multiple of 4; may be missing
    pub projection: Option<Spot>,
    /// written: half [rows][5120], at a multiple of 16; may be missing
    pub output: Option<Spot>,
    /// written: half [640][8][8], at a multiple of 16; may be missing. in place of output, for spark_scan and spark_sift: eight inputs of every row in turn
    pub woven: Option<Spot>,
    /// written: f32 [rows], at a multiple of 4; may be missing
    pub trust: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkHead {
    rows: i32,
    input: u64,
    norm: u64,
    projection: u64,
    output: u64,
    woven: u64,
    trust: u64,
}
const _: () = assert!(size_of::<RawSparkHead>() == 56 && std::mem::offset_of!(RawSparkHead, trust) == 48);

impl SparkHead {
    pub const NAME: &'static str = "draft_spark_head";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(5120)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(5120)])
    }

    /// So many bytes `projection` has; none if the numbers make no size.
    pub fn projection_bytes() -> Option<u64> {
        bytes(32, &[whole(5120)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `woven` has; none if the numbers make no size.
    pub fn woven_bytes() -> Option<u64> {
        bytes(16, &[whole(640), whole(8), whole(8)])
    }

    /// So many bytes `trust` has; none if the numbers make no size.
    pub fn trust_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        self.input.takes("input", Self::input_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.projection.map_or(Ok(()), |spot| spot.takes("projection", Self::projection_bytes(), 4))?;
        self.output.map_or(Ok(()), |spot| spot.takes("output", Self::output_bytes(self.rows), 16))?;
        self.woven.map_or(Ok(()), |spot| spot.takes("woven", Self::woven_bytes(), 16))?;
        self.trust.map_or(Ok(()), |spot| spot.takes("trust", Self::trust_bytes(self.rows), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            self.projection.map(|spot| (Use::In, "projection", spot.first(Self::projection_bytes()))),
            self.output.map(|spot| (Use::Out, "output", spot.first(Self::output_bytes(self.rows)))),
            self.woven.map(|spot| (Use::Out, "woven", spot.first(Self::woven_bytes()))),
            self.trust.map(|spot| (Use::Out, "trust", spot.first(Self::trust_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkHead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkHead {
            rows: self.rows,
            input: ground.address(self.input)?,
            norm: ground.address(self.norm)?,
            projection: self.projection.map_or(Ok(0), |spot| ground.address(spot))?,
            output: self.output.map_or(Ok(0), |spot| ground.address(spot))?,
            woven: self.woven.map_or(Ok(0), |spot| ground.address(spot))?,
            trust: self.trust.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_head)(&raw, queue) }, of.why)
    }
}

/// DRAFT_TOKENS, full vocabulary, greedy or keyed
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkChain {
    pub dead: i32,
    /// read: half [5][129280], at a multiple of 16
    pub logits: Spot,
    /// read: u8 [129280][128], at a multiple of 16
    pub code: Spot,
    /// read: f32 [129280][4], at a multiple of 4
    pub bounds: Spot,
    /// read: u16 [129280][256], at a multiple of 16
    pub markov: Spot,
    /// read: half [129280][256], at a multiple of 16
    pub embed: Spot,
    /// read: f32 [129280][4], at a multiple of 4
    pub token: Spot,
    /// read: f32 [129280], at a multiple of 4
    pub error: Spot,
    /// read: u64 [1], at a multiple of 8
    pub anchor: Spot,
    /// read: f32 [1], at a multiple of 4
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [5], at a multiple of 8
    pub positions: Spot,
    /// read and written: i32 [5], at a multiple of 4. INT_MIN between launches
    pub floor: Spot,
    /// work space: i32 [43][2], at a multiple of 4
    pub best: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero between launches
    pub arrived: Spot,
    /// read and written: i32 [2], at a multiple of 4. initially zero
    pub flag: Spot,
    /// written: u64 [5], at a multiple of 8
    pub tokens: Spot,
    /// read and written: f32 [10], at a multiple of 4; may be missing. first half from spark_head
    pub trust: Option<Spot>,
    /// read: f32 [256], at a multiple of 4; may be missing
    pub trust_embed: Option<Spot>,
    /// read: f32 [1], at a multiple of 4; may be missing
    pub row_cost: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkChain {
    dead: i32,
    logits: u64,
    code: u64,
    bounds: u64,
    markov: u64,
    embed: u64,
    token: u64,
    error: u64,
    anchor: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    floor: u64,
    best: u64,
    arrived: u64,
    flag: u64,
    tokens: u64,
    trust: u64,
    trust_embed: u64,
    row_cost: u64,
}
const _: () = assert!(size_of::<RawSparkChain>() == 160 && std::mem::offset_of!(RawSparkChain, row_cost) == 152);

impl SparkChain {
    pub const NAME: &'static str = "draft_spark_chain";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(129280)])
    }

    /// So many bytes `code` has; none if the numbers make no size.
    pub fn code_bytes() -> Option<u64> {
        bytes(8, &[whole(129280), whole(128)])
    }

    /// So many bytes `bounds` has; none if the numbers make no size.
    pub fn bounds_bytes() -> Option<u64> {
        bytes(32, &[whole(129280), whole(4)])
    }

    /// So many bytes `markov` has; none if the numbers make no size.
    pub fn markov_bytes() -> Option<u64> {
        bytes(16, &[whole(129280), whole(256)])
    }

    /// So many bytes `embed` has; none if the numbers make no size.
    pub fn embed_bytes() -> Option<u64> {
        bytes(16, &[whole(129280), whole(256)])
    }

    /// So many bytes `token` has; none if the numbers make no size.
    pub fn token_bytes() -> Option<u64> {
        bytes(32, &[whole(129280), whole(4)])
    }

    /// So many bytes `error` has; none if the numbers make no size.
    pub fn error_bytes() -> Option<u64> {
        bytes(32, &[whole(129280)])
    }

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `floor` has; none if the numbers make no size.
    pub fn floor_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes() -> Option<u64> {
        bytes(32, &[whole(43), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `flag` has; none if the numbers make no size.
    pub fn flag_bytes() -> Option<u64> {
        bytes(32, &[whole(2)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `trust` has; none if the numbers make no size.
    pub fn trust_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust_embed` has; none if the numbers make no size.
    pub fn trust_embed_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `row_cost` has; none if the numbers make no size.
    pub fn row_cost_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.logits.takes("logits", Self::logits_bytes(), 16)?;
        self.code.takes("code", Self::code_bytes(), 16)?;
        self.bounds.takes("bounds", Self::bounds_bytes(), 4)?;
        self.markov.takes("markov", Self::markov_bytes(), 16)?;
        self.embed.takes("embed", Self::embed_bytes(), 16)?;
        self.token.takes("token", Self::token_bytes(), 4)?;
        self.error.takes("error", Self::error_bytes(), 4)?;
        self.anchor.takes("anchor", Self::anchor_bytes(), 8)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.floor.takes("floor", Self::floor_bytes(), 4)?;
        self.best.takes("best", Self::best_bytes(), 4)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.flag.takes("flag", Self::flag_bytes(), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(), 8)?;
        self.trust.map_or(Ok(()), |spot| spot.takes("trust", Self::trust_bytes(), 4))?;
        self.trust_embed.map_or(Ok(()), |spot| spot.takes("trust_embed", Self::trust_embed_bytes(), 4))?;
        self.row_cost.map_or(Ok(()), |spot| spot.takes("row_cost", Self::row_cost_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "logits", self.logits.first(Self::logits_bytes()))),
            Some((Use::In, "code", self.code.first(Self::code_bytes()))),
            Some((Use::In, "bounds", self.bounds.first(Self::bounds_bytes()))),
            Some((Use::In, "markov", self.markov.first(Self::markov_bytes()))),
            Some((Use::In, "embed", self.embed.first(Self::embed_bytes()))),
            Some((Use::In, "token", self.token.first(Self::token_bytes()))),
            Some((Use::In, "error", self.error.first(Self::error_bytes()))),
            Some((Use::In, "anchor", self.anchor.first(Self::anchor_bytes()))),
            Some((Use::In, "temperature", self.temperature.first(Self::temperature_bytes()))),
            Some((Use::In, "key", self.key.first(Self::key_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::InOut, "floor", self.floor.first(Self::floor_bytes()))),
            Some((Use::Work, "best", self.best.first(Self::best_bytes()))),
            Some((Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes()))),
            Some((Use::InOut, "flag", self.flag.first(Self::flag_bytes()))),
            Some((Use::Out, "tokens", self.tokens.first(Self::tokens_bytes()))),
            self.trust.map(|spot| (Use::InOut, "trust", spot.first(Self::trust_bytes()))),
            self.trust_embed.map(|spot| (Use::In, "trust_embed", spot.first(Self::trust_embed_bytes()))),
            self.row_cost.map(|spot| (Use::In, "row_cost", spot.first(Self::row_cost_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkChain> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkChain {
            dead: self.dead,
            logits: ground.address(self.logits)?,
            code: ground.address(self.code)?,
            bounds: ground.address(self.bounds)?,
            markov: ground.address(self.markov)?,
            embed: ground.address(self.embed)?,
            token: ground.address(self.token)?,
            error: ground.address(self.error)?,
            anchor: ground.address(self.anchor)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            floor: ground.address(self.floor)?,
            best: ground.address(self.best)?,
            arrived: ground.address(self.arrived)?,
            flag: ground.address(self.flag)?,
            tokens: ground.address(self.tokens)?,
            trust: self.trust.map_or(Ok(0), |spot| ground.address(spot))?,
            trust_embed: self.trust_embed.map_or(Ok(0), |spot| ground.address(spot))?,
            row_cost: self.row_cost.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_chain)(&raw, queue) }, of.why)
    }
}

/// DRAFT_TOKENS, four quarters, separate boxes as spark_verify_four, greedy or keyed
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkChainFour {
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [1040], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [1040], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [1040], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [1040], at a multiple of 16
    pub box3: Spot,
    pub dead: i32,
    /// read: half [5][32320], at a multiple of 16
    pub logits: Spot,
    /// read: u8 [32320][128], at a multiple of 16
    pub code: Spot,
    /// read: f32 [32320][4], at a multiple of 4
    pub bounds: Spot,
    /// read: u16 [32320][256], at a multiple of 16
    pub markov: Spot,
    /// read: half [129280][256], at a multiple of 16
    pub embed: Spot,
    /// read: f32 [129280][4], at a multiple of 4
    pub token: Spot,
    /// read: f32 [129280], at a multiple of 4
    pub error: Spot,
    /// read: u64 [1], at a multiple of 8
    pub anchor: Spot,
    /// read: f32 [1], at a multiple of 4
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [5], at a multiple of 8
    pub positions: Spot,
    /// read and written: i32 [5], at a multiple of 4. INT_MIN between launches
    pub floor: Spot,
    /// work space: i32 [43][2], at a multiple of 4
    pub best: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero between launches
    pub arrived: Spot,
    /// read and written: i32 [2], at a multiple of 4. initially zero
    pub flag: Spot,
    /// written: u64 [5], at a multiple of 8
    pub tokens: Spot,
    /// read and written: f32 [10], at a multiple of 4; may be missing. first half from spark_head
    pub trust: Option<Spot>,
    /// read: f32 [256], at a multiple of 4; may be missing
    pub trust_embed: Option<Spot>,
    /// read: f32 [1], at a multiple of 4; may be missing
    pub row_cost: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkChainFour {
    rank: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    dead: i32,
    logits: u64,
    code: u64,
    bounds: u64,
    markov: u64,
    embed: u64,
    token: u64,
    error: u64,
    anchor: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    floor: u64,
    best: u64,
    arrived: u64,
    flag: u64,
    tokens: u64,
    trust: u64,
    trust_embed: u64,
    row_cost: u64,
}
const _: () = assert!(size_of::<RawSparkChainFour>() == 200 && std::mem::offset_of!(RawSparkChainFour, row_cost) == 192);

impl SparkChainFour {
    pub const NAME: &'static str = "draft_spark_chain_four";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(32320)])
    }

    /// So many bytes `code` has; none if the numbers make no size.
    pub fn code_bytes() -> Option<u64> {
        bytes(8, &[whole(32320), whole(128)])
    }

    /// So many bytes `bounds` has; none if the numbers make no size.
    pub fn bounds_bytes() -> Option<u64> {
        bytes(32, &[whole(32320), whole(4)])
    }

    /// So many bytes `markov` has; none if the numbers make no size.
    pub fn markov_bytes() -> Option<u64> {
        bytes(16, &[whole(32320), whole(256)])
    }

    /// So many bytes `embed` has; none if the numbers make no size.
    pub fn embed_bytes() -> Option<u64> {
        bytes(16, &[whole(129280), whole(256)])
    }

    /// So many bytes `token` has; none if the numbers make no size.
    pub fn token_bytes() -> Option<u64> {
        bytes(32, &[whole(129280), whole(4)])
    }

    /// So many bytes `error` has; none if the numbers make no size.
    pub fn error_bytes() -> Option<u64> {
        bytes(32, &[whole(129280)])
    }

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `floor` has; none if the numbers make no size.
    pub fn floor_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes() -> Option<u64> {
        bytes(32, &[whole(43), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `flag` has; none if the numbers make no size.
    pub fn flag_bytes() -> Option<u64> {
        bytes(32, &[whole(2)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `trust` has; none if the numbers make no size.
    pub fn trust_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust_embed` has; none if the numbers make no size.
    pub fn trust_embed_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `row_cost` has; none if the numbers make no size.
    pub fn row_cost_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        self.logits.takes("logits", Self::logits_bytes(), 16)?;
        self.code.takes("code", Self::code_bytes(), 16)?;
        self.bounds.takes("bounds", Self::bounds_bytes(), 4)?;
        self.markov.takes("markov", Self::markov_bytes(), 16)?;
        self.embed.takes("embed", Self::embed_bytes(), 16)?;
        self.token.takes("token", Self::token_bytes(), 4)?;
        self.error.takes("error", Self::error_bytes(), 4)?;
        self.anchor.takes("anchor", Self::anchor_bytes(), 8)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.floor.takes("floor", Self::floor_bytes(), 4)?;
        self.best.takes("best", Self::best_bytes(), 4)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.flag.takes("flag", Self::flag_bytes(), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(), 8)?;
        self.trust.map_or(Ok(()), |spot| spot.takes("trust", Self::trust_bytes(), 4))?;
        self.trust_embed.map_or(Ok(()), |spot| spot.takes("trust_embed", Self::trust_embed_bytes(), 4))?;
        self.row_cost.map_or(Ok(()), |spot| spot.takes("row_cost", Self::row_cost_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes()))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes()))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes()))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes()))),
            Some((Use::In, "logits", self.logits.first(Self::logits_bytes()))),
            Some((Use::In, "code", self.code.first(Self::code_bytes()))),
            Some((Use::In, "bounds", self.bounds.first(Self::bounds_bytes()))),
            Some((Use::In, "markov", self.markov.first(Self::markov_bytes()))),
            Some((Use::In, "embed", self.embed.first(Self::embed_bytes()))),
            Some((Use::In, "token", self.token.first(Self::token_bytes()))),
            Some((Use::In, "error", self.error.first(Self::error_bytes()))),
            Some((Use::In, "anchor", self.anchor.first(Self::anchor_bytes()))),
            Some((Use::In, "temperature", self.temperature.first(Self::temperature_bytes()))),
            Some((Use::In, "key", self.key.first(Self::key_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::InOut, "floor", self.floor.first(Self::floor_bytes()))),
            Some((Use::Work, "best", self.best.first(Self::best_bytes()))),
            Some((Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes()))),
            Some((Use::InOut, "flag", self.flag.first(Self::flag_bytes()))),
            Some((Use::Out, "tokens", self.tokens.first(Self::tokens_bytes()))),
            self.trust.map(|spot| (Use::InOut, "trust", spot.first(Self::trust_bytes()))),
            self.trust_embed.map(|spot| (Use::In, "trust_embed", spot.first(Self::trust_embed_bytes()))),
            self.row_cost.map(|spot| (Use::In, "row_cost", spot.first(Self::row_cost_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkChainFour> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkChainFour {
            rank: self.rank,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            dead: self.dead,
            logits: ground.address(self.logits)?,
            code: ground.address(self.code)?,
            bounds: ground.address(self.bounds)?,
            markov: ground.address(self.markov)?,
            embed: ground.address(self.embed)?,
            token: ground.address(self.token)?,
            error: ground.address(self.error)?,
            anchor: ground.address(self.anchor)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            floor: ground.address(self.floor)?,
            best: ground.address(self.best)?,
            arrived: ground.address(self.arrived)?,
            flag: ground.address(self.flag)?,
            tokens: ground.address(self.tokens)?,
            trust: self.trust.map_or(Ok(0), |spot| ground.address(spot))?,
            trust_embed: self.trust_embed.map_or(Ok(0), |spot| ground.address(spot))?,
            row_cost: self.row_cost.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_chain_four)(&raw, queue) }, of.why)
    }
}

/// Multi-chat DRAFT_TOKENS (2..=4 chats) with optional fused spark_note in one TP4 launch, reading the Q4 table once per step and exchanging all chats together
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkChainFourMany {
    /// 2..=4
    pub chats: i32,
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [1040], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [1040], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [1040], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [1040], at a multiple of 16
    pub box3: Spot,
    pub dead: i32,
    /// read: half [chats * 5][32320], at a multiple of 16
    pub logits: Spot,
    /// read: u8 [32320][128], at a multiple of 16
    pub code: Spot,
    /// read: f32 [32320][4], at a multiple of 4
    pub bounds: Spot,
    /// read: u16 [32320][256], at a multiple of 16
    pub markov: Spot,
    /// read: half [129280][256], at a multiple of 16
    pub embed: Spot,
    /// read: f32 [129280][4], at a multiple of 4
    pub token: Spot,
    /// read: f32 [129280], at a multiple of 4
    pub error: Spot,
    /// read and written: i32 [16], at a multiple of 16. anchor64, key64, temp, row_cost, floor[5], arrived, flag[2], pad
    pub control0: Spot,
    /// read and written: i32 [16], at a multiple of 16
    pub control1: Spot,
    /// read and written: i32 [16], at a multiple of 16; may be missing
    pub control2: Option<Spot>,
    /// read and written: i32 [16], at a multiple of 16; may be missing
    pub control3: Option<Spot>,
    /// read: u64 [5], at a multiple of 8
    pub positions0: Spot,
    /// read: u64 [5], at a multiple of 8
    pub positions1: Spot,
    /// read: u64 [5], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// read: u64 [5], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// work space: i32 [43][2], at a multiple of 4
    pub best: Spot,
    /// written: u64 [5], at a multiple of 8
    pub tokens0: Spot,
    /// written: u64 [5], at a multiple of 8
    pub tokens1: Spot,
    /// written: u64 [5], at a multiple of 8; may be missing
    pub tokens2: Option<Spot>,
    /// written: u64 [5], at a multiple of 8; may be missing
    pub tokens3: Option<Spot>,
    /// read and written: f32 [10], at a multiple of 16
    pub trust0: Spot,
    /// read and written: f32 [10], at a multiple of 16
    pub trust1: Spot,
    /// read and written: f32 [10], at a multiple of 16; may be missing
    pub trust2: Option<Spot>,
    /// read and written: f32 [10], at a multiple of 16; may be missing
    pub trust3: Option<Spot>,
    /// read: f32 [256], at a multiple of 4
    pub trust_embed: Spot,
    /// read and written: i32 [14], at a multiple of 4; may be missing
    pub report0: Option<Spot>,
    /// read and written: i32 [14], at a multiple of 4; may be missing
    pub report1: Option<Spot>,
    /// read and written: i32 [14], at a multiple of 4; may be missing
    pub report2: Option<Spot>,
    /// read and written: i32 [14], at a multiple of 4; may be missing
    pub report3: Option<Spot>,
    /// written: f32 [5], at a multiple of 4; may be missing
    pub confidence: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkChainFourMany {
    chats: i32,
    rank: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    dead: i32,
    logits: u64,
    code: u64,
    bounds: u64,
    markov: u64,
    embed: u64,
    token: u64,
    error: u64,
    control0: u64,
    control1: u64,
    control2: u64,
    control3: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    best: u64,
    tokens0: u64,
    tokens1: u64,
    tokens2: u64,
    tokens3: u64,
    trust0: u64,
    trust1: u64,
    trust2: u64,
    trust3: u64,
    trust_embed: u64,
    report0: u64,
    report1: u64,
    report2: u64,
    report3: u64,
    confidence: u64,
}
const _: () = assert!(size_of::<RawSparkChainFourMany>() == 288 && std::mem::offset_of!(RawSparkChainFourMany, confidence) == 280);

impl SparkChainFourMany {
    pub const NAME: &'static str = "draft_spark_chain_four_many";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(1040)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(5)), whole(32320)])
    }

    /// So many bytes `code` has; none if the numbers make no size.
    pub fn code_bytes() -> Option<u64> {
        bytes(8, &[whole(32320), whole(128)])
    }

    /// So many bytes `bounds` has; none if the numbers make no size.
    pub fn bounds_bytes() -> Option<u64> {
        bytes(32, &[whole(32320), whole(4)])
    }

    /// So many bytes `markov` has; none if the numbers make no size.
    pub fn markov_bytes() -> Option<u64> {
        bytes(16, &[whole(32320), whole(256)])
    }

    /// So many bytes `embed` has; none if the numbers make no size.
    pub fn embed_bytes() -> Option<u64> {
        bytes(16, &[whole(129280), whole(256)])
    }

    /// So many bytes `token` has; none if the numbers make no size.
    pub fn token_bytes() -> Option<u64> {
        bytes(32, &[whole(129280), whole(4)])
    }

    /// So many bytes `error` has; none if the numbers make no size.
    pub fn error_bytes() -> Option<u64> {
        bytes(32, &[whole(129280)])
    }

    /// So many bytes `control0` has; none if the numbers make no size.
    pub fn control0_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control1` has; none if the numbers make no size.
    pub fn control1_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control2` has; none if the numbers make no size.
    pub fn control2_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control3` has; none if the numbers make no size.
    pub fn control3_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `positions2` has; none if the numbers make no size.
    pub fn positions2_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `positions3` has; none if the numbers make no size.
    pub fn positions3_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes() -> Option<u64> {
        bytes(32, &[whole(43), whole(2)])
    }

    /// So many bytes `tokens0` has; none if the numbers make no size.
    pub fn tokens0_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `tokens1` has; none if the numbers make no size.
    pub fn tokens1_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `tokens2` has; none if the numbers make no size.
    pub fn tokens2_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `tokens3` has; none if the numbers make no size.
    pub fn tokens3_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `trust0` has; none if the numbers make no size.
    pub fn trust0_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust1` has; none if the numbers make no size.
    pub fn trust1_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust2` has; none if the numbers make no size.
    pub fn trust2_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust3` has; none if the numbers make no size.
    pub fn trust3_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust_embed` has; none if the numbers make no size.
    pub fn trust_embed_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `report0` has; none if the numbers make no size.
    pub fn report0_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `report1` has; none if the numbers make no size.
    pub fn report1_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `report2` has; none if the numbers make no size.
    pub fn report2_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `report3` has; none if the numbers make no size.
    pub fn report3_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `confidence` has; none if the numbers make no size.
    pub fn confidence_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 2..=4)?;
        range("rank", &[self.rank], 0..=3)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        self.logits.takes("logits", Self::logits_bytes(self.chats), 16)?;
        self.code.takes("code", Self::code_bytes(), 16)?;
        self.bounds.takes("bounds", Self::bounds_bytes(), 4)?;
        self.markov.takes("markov", Self::markov_bytes(), 16)?;
        self.embed.takes("embed", Self::embed_bytes(), 16)?;
        self.token.takes("token", Self::token_bytes(), 4)?;
        self.error.takes("error", Self::error_bytes(), 4)?;
        self.control0.takes("control0", Self::control0_bytes(), 16)?;
        self.control1.takes("control1", Self::control1_bytes(), 16)?;
        self.control2.map_or(Ok(()), |spot| spot.takes("control2", Self::control2_bytes(), 16))?;
        self.control3.map_or(Ok(()), |spot| spot.takes("control3", Self::control3_bytes(), 16))?;
        self.positions0.takes("positions0", Self::positions0_bytes(), 8)?;
        self.positions1.takes("positions1", Self::positions1_bytes(), 8)?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(), 8))?;
        self.best.takes("best", Self::best_bytes(), 4)?;
        self.tokens0.takes("tokens0", Self::tokens0_bytes(), 8)?;
        self.tokens1.takes("tokens1", Self::tokens1_bytes(), 8)?;
        self.tokens2.map_or(Ok(()), |spot| spot.takes("tokens2", Self::tokens2_bytes(), 8))?;
        self.tokens3.map_or(Ok(()), |spot| spot.takes("tokens3", Self::tokens3_bytes(), 8))?;
        self.trust0.takes("trust0", Self::trust0_bytes(), 16)?;
        self.trust1.takes("trust1", Self::trust1_bytes(), 16)?;
        self.trust2.map_or(Ok(()), |spot| spot.takes("trust2", Self::trust2_bytes(), 16))?;
        self.trust3.map_or(Ok(()), |spot| spot.takes("trust3", Self::trust3_bytes(), 16))?;
        self.trust_embed.takes("trust_embed", Self::trust_embed_bytes(), 4)?;
        self.report0.map_or(Ok(()), |spot| spot.takes("report0", Self::report0_bytes(), 4))?;
        self.report1.map_or(Ok(()), |spot| spot.takes("report1", Self::report1_bytes(), 4))?;
        self.report2.map_or(Ok(()), |spot| spot.takes("report2", Self::report2_bytes(), 4))?;
        self.report3.map_or(Ok(()), |spot| spot.takes("report3", Self::report3_bytes(), 4))?;
        self.confidence.map_or(Ok(()), |spot| spot.takes("confidence", Self::confidence_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes()))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes()))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes()))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes()))),
            Some((Use::In, "logits", self.logits.first(Self::logits_bytes(self.chats)))),
            Some((Use::In, "code", self.code.first(Self::code_bytes()))),
            Some((Use::In, "bounds", self.bounds.first(Self::bounds_bytes()))),
            Some((Use::In, "markov", self.markov.first(Self::markov_bytes()))),
            Some((Use::In, "embed", self.embed.first(Self::embed_bytes()))),
            Some((Use::In, "token", self.token.first(Self::token_bytes()))),
            Some((Use::In, "error", self.error.first(Self::error_bytes()))),
            Some((Use::InOut, "control0", self.control0.first(Self::control0_bytes()))),
            Some((Use::InOut, "control1", self.control1.first(Self::control1_bytes()))),
            self.control2.map(|spot| (Use::InOut, "control2", spot.first(Self::control2_bytes()))),
            self.control3.map(|spot| (Use::InOut, "control3", spot.first(Self::control3_bytes()))),
            Some((Use::In, "positions0", self.positions0.first(Self::positions0_bytes()))),
            Some((Use::In, "positions1", self.positions1.first(Self::positions1_bytes()))),
            self.positions2.map(|spot| (Use::In, "positions2", spot.first(Self::positions2_bytes()))),
            self.positions3.map(|spot| (Use::In, "positions3", spot.first(Self::positions3_bytes()))),
            Some((Use::Work, "best", self.best.first(Self::best_bytes()))),
            Some((Use::Out, "tokens0", self.tokens0.first(Self::tokens0_bytes()))),
            Some((Use::Out, "tokens1", self.tokens1.first(Self::tokens1_bytes()))),
            self.tokens2.map(|spot| (Use::Out, "tokens2", spot.first(Self::tokens2_bytes()))),
            self.tokens3.map(|spot| (Use::Out, "tokens3", spot.first(Self::tokens3_bytes()))),
            Some((Use::InOut, "trust0", self.trust0.first(Self::trust0_bytes()))),
            Some((Use::InOut, "trust1", self.trust1.first(Self::trust1_bytes()))),
            self.trust2.map(|spot| (Use::InOut, "trust2", spot.first(Self::trust2_bytes()))),
            self.trust3.map(|spot| (Use::InOut, "trust3", spot.first(Self::trust3_bytes()))),
            Some((Use::In, "trust_embed", self.trust_embed.first(Self::trust_embed_bytes()))),
            self.report0.map(|spot| (Use::InOut, "report0", spot.first(Self::report0_bytes()))),
            self.report1.map(|spot| (Use::InOut, "report1", spot.first(Self::report1_bytes()))),
            self.report2.map(|spot| (Use::InOut, "report2", spot.first(Self::report2_bytes()))),
            self.report3.map(|spot| (Use::InOut, "report3", spot.first(Self::report3_bytes()))),
            self.confidence.map(|spot| (Use::Out, "confidence", spot.first(Self::confidence_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkChainFourMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkChainFourMany {
            chats: self.chats,
            rank: self.rank,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            dead: self.dead,
            logits: ground.address(self.logits)?,
            code: ground.address(self.code)?,
            bounds: ground.address(self.bounds)?,
            markov: ground.address(self.markov)?,
            embed: ground.address(self.embed)?,
            token: ground.address(self.token)?,
            error: ground.address(self.error)?,
            control0: ground.address(self.control0)?,
            control1: ground.address(self.control1)?,
            control2: self.control2.map_or(Ok(0), |spot| ground.address(spot))?,
            control3: self.control3.map_or(Ok(0), |spot| ground.address(spot))?,
            positions0: ground.address(self.positions0)?,
            positions1: ground.address(self.positions1)?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            best: ground.address(self.best)?,
            tokens0: ground.address(self.tokens0)?,
            tokens1: ground.address(self.tokens1)?,
            tokens2: self.tokens2.map_or(Ok(0), |spot| ground.address(spot))?,
            tokens3: self.tokens3.map_or(Ok(0), |spot| ground.address(spot))?,
            trust0: ground.address(self.trust0)?,
            trust1: ground.address(self.trust1)?,
            trust2: self.trust2.map_or(Ok(0), |spot| ground.address(spot))?,
            trust3: self.trust3.map_or(Ok(0), |spot| ground.address(spot))?,
            trust_embed: ground.address(self.trust_embed)?,
            report0: self.report0.map_or(Ok(0), |spot| ground.address(spot))?,
            report1: self.report1.map_or(Ok(0), |spot| ground.address(spot))?,
            report2: self.report2.map_or(Ok(0), |spot| ground.address(spot))?,
            report3: self.report3.map_or(Ok(0), |spot| ground.address(spot))?,
            confidence: self.confidence.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_chain_four_many)(&raw, queue) }, of.why)
    }
}

/// Five Q4 proposals and the exact scores used to draw them, full vocabulary
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkDraw {
    pub dead: i32,
    /// read: half [5][129280], at a multiple of 16
    pub logits: Spot,
    /// read: f32 [1], at a multiple of 4. positive
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [5], at a multiple of 8. predicted places
    pub positions: Spot,
    /// written: f32 [5][129280], at a multiple of 4
    pub scores: Spot,
    /// written: u64 [5][2], at a multiple of 8. token id, predicted place
    pub drawn: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero between calls
    pub arrived: Spot,
    /// read: u8 [129280][128], at a multiple of 16
    pub code: Spot,
    /// read: f32 [129280][4], at a multiple of 4
    pub bounds: Spot,
    /// read: half [129280][256], at a multiple of 16
    pub embed: Spot,
    /// read: f32 [129280][4], at a multiple of 4
    pub token: Spot,
    /// read: u64 [1], at a multiple of 8
    pub anchor: Spot,
    /// work space: i32 [43][2], at a multiple of 4
    pub best: Spot,
    /// read and written: i32 [2], at a multiple of 4. initially zero
    pub flag: Spot,
    /// written: u64 [5], at a multiple of 8
    pub tokens: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkDraw {
    dead: i32,
    logits: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    scores: u64,
    drawn: u64,
    arrived: u64,
    code: u64,
    bounds: u64,
    embed: u64,
    token: u64,
    anchor: u64,
    best: u64,
    flag: u64,
    tokens: u64,
}
const _: () = assert!(size_of::<RawSparkDraw>() == 128 && std::mem::offset_of!(RawSparkDraw, tokens) == 120);

impl SparkDraw {
    pub const NAME: &'static str = "draft_spark_draw";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(129280)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(129280)])
    }

    /// So many bytes `drawn` has; none if the numbers make no size.
    pub fn drawn_bytes() -> Option<u64> {
        bytes(64, &[whole(5), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `code` has; none if the numbers make no size.
    pub fn code_bytes() -> Option<u64> {
        bytes(8, &[whole(129280), whole(128)])
    }

    /// So many bytes `bounds` has; none if the numbers make no size.
    pub fn bounds_bytes() -> Option<u64> {
        bytes(32, &[whole(129280), whole(4)])
    }

    /// So many bytes `embed` has; none if the numbers make no size.
    pub fn embed_bytes() -> Option<u64> {
        bytes(16, &[whole(129280), whole(256)])
    }

    /// So many bytes `token` has; none if the numbers make no size.
    pub fn token_bytes() -> Option<u64> {
        bytes(32, &[whole(129280), whole(4)])
    }

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes() -> Option<u64> {
        bytes(32, &[whole(43), whole(2)])
    }

    /// So many bytes `flag` has; none if the numbers make no size.
    pub fn flag_bytes() -> Option<u64> {
        bytes(32, &[whole(2)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.logits.takes("logits", Self::logits_bytes(), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.drawn.takes("drawn", Self::drawn_bytes(), 8)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.code.takes("code", Self::code_bytes(), 16)?;
        self.bounds.takes("bounds", Self::bounds_bytes(), 4)?;
        self.embed.takes("embed", Self::embed_bytes(), 16)?;
        self.token.takes("token", Self::token_bytes(), 4)?;
        self.anchor.takes("anchor", Self::anchor_bytes(), 8)?;
        self.best.takes("best", Self::best_bytes(), 4)?;
        self.flag.takes("flag", Self::flag_bytes(), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "logits", self.logits.first(Self::logits_bytes())),
            (Use::In, "temperature", self.temperature.first(Self::temperature_bytes())),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "drawn", self.drawn.first(Self::drawn_bytes())),
            (Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes())),
            (Use::In, "code", self.code.first(Self::code_bytes())),
            (Use::In, "bounds", self.bounds.first(Self::bounds_bytes())),
            (Use::In, "embed", self.embed.first(Self::embed_bytes())),
            (Use::In, "token", self.token.first(Self::token_bytes())),
            (Use::In, "anchor", self.anchor.first(Self::anchor_bytes())),
            (Use::Work, "best", self.best.first(Self::best_bytes())),
            (Use::InOut, "flag", self.flag.first(Self::flag_bytes())),
            (Use::Out, "tokens", self.tokens.first(Self::tokens_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkDraw> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkDraw {
            dead: self.dead,
            logits: ground.address(self.logits)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            scores: ground.address(self.scores)?,
            drawn: ground.address(self.drawn)?,
            arrived: ground.address(self.arrived)?,
            code: ground.address(self.code)?,
            bounds: ground.address(self.bounds)?,
            embed: ground.address(self.embed)?,
            token: ground.address(self.token)?,
            anchor: ground.address(self.anchor)?,
            best: ground.address(self.best)?,
            flag: ground.address(self.flag)?,
            tokens: ground.address(self.tokens)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_draw)(&raw, queue) }, of.why)
    }
}

/// Compare the recorded proposals to the target laws, full vocabulary
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkWeigh {
    /// 1..=6
    pub rows: i32,
    pub dead: i32,
    /// read: half [rows][129280], at a multiple of 16
    pub logits: Spot,
    /// read: f32 [1], at a multiple of 4. positive
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [rows], at a multiple of 8. input places
    pub positions: Spot,
    /// read: f32 [5][129280], at a multiple of 4
    pub scores: Spot,
    /// read and written: u64 [5][2], at a multiple of 8. token id, predicted place
    pub drawn: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero between calls
    pub arrived: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// read and written: i32 [4], at a multiple of 4. prefix, law, count of foreign guesses, reserved
    pub state: Spot,
    /// read and written: f32 [2], at a multiple of 4
    pub norm: Spot,
    /// work space: f32 [(2 * rows) - 1][64][2], at a multiple of 4
    pub part: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkWeigh {
    rows: i32,
    dead: i32,
    logits: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    scores: u64,
    drawn: u64,
    arrived: u64,
    drafts: u64,
    state: u64,
    norm: u64,
    part: u64,
}
const _: () = assert!(size_of::<RawSparkWeigh>() == 96 && std::mem::offset_of!(RawSparkWeigh, part) == 88);

impl SparkWeigh {
    pub const NAME: &'static str = "draft_spark_weigh";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(129280)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(129280)])
    }

    /// So many bytes `drawn` has; none if the numbers make no size.
    pub fn drawn_bytes() -> Option<u64> {
        bytes(64, &[whole(5), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(2)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[less(times(whole(2), whole(rows)), whole(1)), whole(64), whole(2)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.drawn.takes("drawn", Self::drawn_bytes(), 8)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.state.takes("state", Self::state_bytes(), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.part.takes("part", Self::part_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.rows))),
            (Use::In, "temperature", self.temperature.first(Self::temperature_bytes())),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes())),
            (Use::InOut, "drawn", self.drawn.first(Self::drawn_bytes())),
            (Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes())),
            (Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows))),
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "norm", self.norm.first(Self::norm_bytes())),
            (Use::Work, "part", self.part.first(Self::part_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkWeigh> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkWeigh {
            rows: self.rows,
            dead: self.dead,
            logits: ground.address(self.logits)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            scores: ground.address(self.scores)?,
            drawn: ground.address(self.drawn)?,
            arrived: ground.address(self.arrived)?,
            drafts: ground.address(self.drafts)?,
            state: ground.address(self.state)?,
            norm: ground.address(self.norm)?,
            part: ground.address(self.part)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_weigh)(&raw, queue) }, of.why)
    }
}

/// Draw the residual or bonus and consume recorded places, full vocabulary
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkLast {
    /// 1..=6
    pub rows: i32,
    pub dead: i32,
    /// read: half [rows][129280], at a multiple of 16
    pub logits: Spot,
    /// read: f32 [1], at a multiple of 4. positive
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [rows], at a multiple of 8. input places
    pub positions: Spot,
    /// read: f32 [5][129280], at a multiple of 4
    pub scores: Spot,
    /// read and written: u64 [5][2], at a multiple of 8. token id, predicted place
    pub drawn: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero between calls
    pub arrived: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// read and written: i32 [4], at a multiple of 4. prefix, law, count of foreign guesses, reserved
    pub state: Spot,
    /// read and written: f32 [2], at a multiple of 4
    pub norm: Spot,
    /// work space: i32 [64][4], at a multiple of 4
    pub best: Spot,
    /// written: u64 [rows], at a multiple of 8
    pub tokens: Spot,
    /// written: i32 [1], at a multiple of 4
    pub kept: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkLast {
    rows: i32,
    dead: i32,
    logits: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    scores: u64,
    drawn: u64,
    arrived: u64,
    drafts: u64,
    state: u64,
    norm: u64,
    best: u64,
    tokens: u64,
    kept: u64,
}
const _: () = assert!(size_of::<RawSparkLast>() == 112 && std::mem::offset_of!(RawSparkLast, kept) == 104);

impl SparkLast {
    pub const NAME: &'static str = "draft_spark_last";

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(129280)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(129280)])
    }

    /// So many bytes `drawn` has; none if the numbers make no size.
    pub fn drawn_bytes() -> Option<u64> {
        bytes(64, &[whole(5), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(2)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes() -> Option<u64> {
        bytes(32, &[whole(64), whole(4)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.drawn.takes("drawn", Self::drawn_bytes(), 8)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.state.takes("state", Self::state_bytes(), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.best.takes("best", Self::best_bytes(), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(self.rows), 8)?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.rows))),
            (Use::In, "temperature", self.temperature.first(Self::temperature_bytes())),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes())),
            (Use::InOut, "drawn", self.drawn.first(Self::drawn_bytes())),
            (Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes())),
            (Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows))),
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "norm", self.norm.first(Self::norm_bytes())),
            (Use::Work, "best", self.best.first(Self::best_bytes())),
            (Use::Out, "tokens", self.tokens.first(Self::tokens_bytes(self.rows))),
            (Use::Out, "kept", self.kept.first(Self::kept_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkLast> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkLast {
            rows: self.rows,
            dead: self.dead,
            logits: ground.address(self.logits)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            scores: ground.address(self.scores)?,
            drawn: ground.address(self.drawn)?,
            arrived: ground.address(self.arrived)?,
            drafts: ground.address(self.drafts)?,
            state: ground.address(self.state)?,
            norm: ground.address(self.norm)?,
            best: ground.address(self.best)?,
            tokens: ground.address(self.tokens)?,
            kept: ground.address(self.kept)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_last)(&raw, queue) }, of.why)
    }
}

/// Five Q4 proposals and the exact scores used to draw them, TP4
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkDrawFour {
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [1424], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [1424], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [1424], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [1424], at a multiple of 16
    pub box3: Spot,
    pub dead: i32,
    /// read: half [5][32320], at a multiple of 16
    pub logits: Spot,
    /// read: f32 [1], at a multiple of 4. positive
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [5], at a multiple of 8. predicted places
    pub positions: Spot,
    /// written: f32 [5][32320], at a multiple of 4
    pub scores: Spot,
    /// written: u64 [5][2], at a multiple of 8. token id, predicted place
    pub drawn: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero between calls
    pub arrived: Spot,
    /// read: u8 [32320][128], at a multiple of 16
    pub code: Spot,
    /// read: f32 [32320][4], at a multiple of 4
    pub bounds: Spot,
    /// read: half [129280][256], at a multiple of 16
    pub embed: Spot,
    /// read: f32 [129280][4], at a multiple of 4
    pub token: Spot,
    /// read: u64 [1], at a multiple of 8
    pub anchor: Spot,
    /// work space: i32 [43][2], at a multiple of 4
    pub best: Spot,
    /// read and written: i32 [2], at a multiple of 4. initially zero
    pub flag: Spot,
    /// written: u64 [5], at a multiple of 8
    pub tokens: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkDrawFour {
    rank: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    dead: i32,
    logits: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    scores: u64,
    drawn: u64,
    arrived: u64,
    code: u64,
    bounds: u64,
    embed: u64,
    token: u64,
    anchor: u64,
    best: u64,
    flag: u64,
    tokens: u64,
}
const _: () = assert!(size_of::<RawSparkDrawFour>() == 168 && std::mem::offset_of!(RawSparkDrawFour, tokens) == 160);

impl SparkDrawFour {
    pub const NAME: &'static str = "draft_spark_draw_four";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(32320)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(32320)])
    }

    /// So many bytes `drawn` has; none if the numbers make no size.
    pub fn drawn_bytes() -> Option<u64> {
        bytes(64, &[whole(5), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `code` has; none if the numbers make no size.
    pub fn code_bytes() -> Option<u64> {
        bytes(8, &[whole(32320), whole(128)])
    }

    /// So many bytes `bounds` has; none if the numbers make no size.
    pub fn bounds_bytes() -> Option<u64> {
        bytes(32, &[whole(32320), whole(4)])
    }

    /// So many bytes `embed` has; none if the numbers make no size.
    pub fn embed_bytes() -> Option<u64> {
        bytes(16, &[whole(129280), whole(256)])
    }

    /// So many bytes `token` has; none if the numbers make no size.
    pub fn token_bytes() -> Option<u64> {
        bytes(32, &[whole(129280), whole(4)])
    }

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes() -> Option<u64> {
        bytes(32, &[whole(43), whole(2)])
    }

    /// So many bytes `flag` has; none if the numbers make no size.
    pub fn flag_bytes() -> Option<u64> {
        bytes(32, &[whole(2)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        self.logits.takes("logits", Self::logits_bytes(), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.drawn.takes("drawn", Self::drawn_bytes(), 8)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.code.takes("code", Self::code_bytes(), 16)?;
        self.bounds.takes("bounds", Self::bounds_bytes(), 4)?;
        self.embed.takes("embed", Self::embed_bytes(), 16)?;
        self.token.takes("token", Self::token_bytes(), 4)?;
        self.anchor.takes("anchor", Self::anchor_bytes(), 8)?;
        self.best.takes("best", Self::best_bytes(), 4)?;
        self.flag.takes("flag", Self::flag_bytes(), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes())),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes())),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes())),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes())),
            (Use::In, "logits", self.logits.first(Self::logits_bytes())),
            (Use::In, "temperature", self.temperature.first(Self::temperature_bytes())),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes())),
            (Use::Out, "drawn", self.drawn.first(Self::drawn_bytes())),
            (Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes())),
            (Use::In, "code", self.code.first(Self::code_bytes())),
            (Use::In, "bounds", self.bounds.first(Self::bounds_bytes())),
            (Use::In, "embed", self.embed.first(Self::embed_bytes())),
            (Use::In, "token", self.token.first(Self::token_bytes())),
            (Use::In, "anchor", self.anchor.first(Self::anchor_bytes())),
            (Use::Work, "best", self.best.first(Self::best_bytes())),
            (Use::InOut, "flag", self.flag.first(Self::flag_bytes())),
            (Use::Out, "tokens", self.tokens.first(Self::tokens_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkDrawFour> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkDrawFour {
            rank: self.rank,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            dead: self.dead,
            logits: ground.address(self.logits)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            scores: ground.address(self.scores)?,
            drawn: ground.address(self.drawn)?,
            arrived: ground.address(self.arrived)?,
            code: ground.address(self.code)?,
            bounds: ground.address(self.bounds)?,
            embed: ground.address(self.embed)?,
            token: ground.address(self.token)?,
            anchor: ground.address(self.anchor)?,
            best: ground.address(self.best)?,
            flag: ground.address(self.flag)?,
            tokens: ground.address(self.tokens)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_draw_four)(&raw, queue) }, of.why)
    }
}

/// Compare the recorded proposals to the target laws, TP4
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkWeighFour {
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [1424], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [1424], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [1424], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [1424], at a multiple of 16
    pub box3: Spot,
    /// 1..=6
    pub rows: i32,
    pub dead: i32,
    /// read: half [rows][32320], at a multiple of 16
    pub logits: Spot,
    /// read: f32 [1], at a multiple of 4. positive
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [rows], at a multiple of 8. input places
    pub positions: Spot,
    /// read: f32 [5][32320], at a multiple of 4
    pub scores: Spot,
    /// read and written: u64 [5][2], at a multiple of 8. token id, predicted place
    pub drawn: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero between calls
    pub arrived: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// read and written: i32 [4], at a multiple of 4. prefix, law, count of foreign guesses, reserved
    pub state: Spot,
    /// read and written: f32 [2], at a multiple of 4
    pub norm: Spot,
    /// work space: f32 [(2 * rows) - 1][16][2], at a multiple of 4
    pub part: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkWeighFour {
    rank: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    dead: i32,
    logits: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    scores: u64,
    drawn: u64,
    arrived: u64,
    drafts: u64,
    state: u64,
    norm: u64,
    part: u64,
}
const _: () = assert!(size_of::<RawSparkWeighFour>() == 136 && std::mem::offset_of!(RawSparkWeighFour, part) == 128);

impl SparkWeighFour {
    pub const NAME: &'static str = "draft_spark_weigh_four";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32320)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(32320)])
    }

    /// So many bytes `drawn` has; none if the numbers make no size.
    pub fn drawn_bytes() -> Option<u64> {
        bytes(64, &[whole(5), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(2)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[less(times(whole(2), whole(rows)), whole(1)), whole(16), whole(2)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        range("rows", &[self.rows], 1..=6)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.drawn.takes("drawn", Self::drawn_bytes(), 8)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.state.takes("state", Self::state_bytes(), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.part.takes("part", Self::part_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes())),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes())),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes())),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes())),
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.rows))),
            (Use::In, "temperature", self.temperature.first(Self::temperature_bytes())),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes())),
            (Use::InOut, "drawn", self.drawn.first(Self::drawn_bytes())),
            (Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes())),
            (Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows))),
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "norm", self.norm.first(Self::norm_bytes())),
            (Use::Work, "part", self.part.first(Self::part_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkWeighFour> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkWeighFour {
            rank: self.rank,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            dead: self.dead,
            logits: ground.address(self.logits)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            scores: ground.address(self.scores)?,
            drawn: ground.address(self.drawn)?,
            arrived: ground.address(self.arrived)?,
            drafts: ground.address(self.drafts)?,
            state: ground.address(self.state)?,
            norm: ground.address(self.norm)?,
            part: ground.address(self.part)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_weigh_four)(&raw, queue) }, of.why)
    }
}

/// Draw the residual or bonus and consume recorded places, TP4
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkLastFour {
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [1424], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [1424], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [1424], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [1424], at a multiple of 16
    pub box3: Spot,
    /// 1..=6
    pub rows: i32,
    pub dead: i32,
    /// read: half [rows][32320], at a multiple of 16
    pub logits: Spot,
    /// read: f32 [1], at a multiple of 4. positive
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [rows], at a multiple of 8. input places
    pub positions: Spot,
    /// read: f32 [5][32320], at a multiple of 4
    pub scores: Spot,
    /// read and written: u64 [5][2], at a multiple of 8. token id, predicted place
    pub drawn: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero between calls
    pub arrived: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// read and written: i32 [4], at a multiple of 4. prefix, law, count of foreign guesses, reserved
    pub state: Spot,
    /// read and written: f32 [2], at a multiple of 4
    pub norm: Spot,
    /// work space: i32 [16][4], at a multiple of 4
    pub best: Spot,
    /// written: u64 [rows], at a multiple of 8
    pub tokens: Spot,
    /// written: i32 [1], at a multiple of 4
    pub kept: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkLastFour {
    rank: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    dead: i32,
    logits: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    scores: u64,
    drawn: u64,
    arrived: u64,
    drafts: u64,
    state: u64,
    norm: u64,
    best: u64,
    tokens: u64,
    kept: u64,
}
const _: () = assert!(size_of::<RawSparkLastFour>() == 152 && std::mem::offset_of!(RawSparkLastFour, kept) == 144);

impl SparkLastFour {
    pub const NAME: &'static str = "draft_spark_last_four";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(1424)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32320)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(32320)])
    }

    /// So many bytes `drawn` has; none if the numbers make no size.
    pub fn drawn_bytes() -> Option<u64> {
        bytes(64, &[whole(5), whole(2)])
    }

    /// So many bytes `arrived` has; none if the numbers make no size.
    pub fn arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(2)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes() -> Option<u64> {
        bytes(32, &[whole(16), whole(4)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        range("rows", &[self.rows], 1..=6)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.drawn.takes("drawn", Self::drawn_bytes(), 8)?;
        self.arrived.takes("arrived", Self::arrived_bytes(), 4)?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.state.takes("state", Self::state_bytes(), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.best.takes("best", Self::best_bytes(), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(self.rows), 8)?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes())),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes())),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes())),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes())),
            (Use::In, "logits", self.logits.first(Self::logits_bytes(self.rows))),
            (Use::In, "temperature", self.temperature.first(Self::temperature_bytes())),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes())),
            (Use::InOut, "drawn", self.drawn.first(Self::drawn_bytes())),
            (Use::InOut, "arrived", self.arrived.first(Self::arrived_bytes())),
            (Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows))),
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "norm", self.norm.first(Self::norm_bytes())),
            (Use::Work, "best", self.best.first(Self::best_bytes())),
            (Use::Out, "tokens", self.tokens.first(Self::tokens_bytes(self.rows))),
            (Use::Out, "kept", self.kept.first(Self::kept_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkLastFour> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkLastFour {
            rank: self.rank,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            dead: self.dead,
            logits: ground.address(self.logits)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            scores: ground.address(self.scores)?,
            drawn: ground.address(self.drawn)?,
            arrived: ground.address(self.arrived)?,
            drafts: ground.address(self.drafts)?,
            state: ground.address(self.state)?,
            norm: ground.address(self.norm)?,
            best: ground.address(self.best)?,
            tokens: ground.address(self.tokens)?,
            kept: ground.address(self.kept)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_last_four)(&raw, queue) }, of.why)
    }
}

/// Route five guesses and project shared gate and up together
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkOpen {
    /// read: u8 [18][320][32][16], at a multiple of 16
    pub gate: Spot,
    /// read: u8 [18][160], at a multiple of 16
    pub gate_scale: Spot,
    /// read: u8 [18][320][32][16], at a multiple of 16
    pub up: Spot,
    /// read: u8 [18][160], at a multiple of 16
    pub up_scale: Spot,
    /// read: half [5][5120], at a multiple of 16
    pub input: Spot,
    /// read: f32 [128][5120], at a multiple of 4
    pub router: Spot,
    /// read: f32 [128], at a multiple of 4
    pub bias: Spot,
    /// written: half [5][1152], at a multiple of 16
    pub both: Spot,
    /// written: f32 [5][128], at a multiple of 4
    pub logits: Spot,
    /// written: f32 [5][3], at a multiple of 4
    pub probs: Spot,
    /// written: i32 [15], at a multiple of 4
    pub perm: Spot,
    /// written: i32 [15], at a multiple of 4
    pub ids: Spot,
    /// written: i32 [16], at a multiple of 4
    pub off: Spot,
    /// read and written: i32 [1], at a multiple of 4. zero between launches
    pub count: Spot,
    /// 0..=5
    pub late: i32,
    /// read: f32 [5][80][32], at a multiple of 16; may be missing
    pub sums: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing
    pub half: Option<Spot>,
    /// written: f32 [late][4], at a multiple of 16; may be missing
    pub pre: Option<Spot>,
    /// written: f32 [late][20], at a multiple of 16; may be missing
    pub mix: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkOpen {
    gate: u64,
    gate_scale: u64,
    up: u64,
    up_scale: u64,
    input: u64,
    router: u64,
    bias: u64,
    both: u64,
    logits: u64,
    probs: u64,
    perm: u64,
    ids: u64,
    off: u64,
    count: u64,
    late: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawSparkOpen>() == 152 && std::mem::offset_of!(RawSparkOpen, mix) == 144);

impl SparkOpen {
    pub const NAME: &'static str = "draft_spark_open";

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(8, &[whole(18), whole(320), whole(32), whole(16)])
    }

    /// So many bytes `gate_scale` has; none if the numbers make no size.
    pub fn gate_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(18), whole(160)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(18), whole(320), whole(32), whole(16)])
    }

    /// So many bytes `up_scale` has; none if the numbers make no size.
    pub fn up_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(18), whole(160)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(32, &[whole(128), whole(5120)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(128)])
    }

    /// So many bytes `both` has; none if the numbers make no size.
    pub fn both_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(1152)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(128)])
    }

    /// So many bytes `probs` has; none if the numbers make no size.
    pub fn probs_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(3)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes() -> Option<u64> {
        bytes(32, &[whole(15)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes() -> Option<u64> {
        bytes(32, &[whole(15)])
    }

    /// So many bytes `off` has; none if the numbers make no size.
    pub fn off_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `count` has; none if the numbers make no size.
    pub fn count_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.gate_scale.takes("gate_scale", Self::gate_scale_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.up_scale.takes("up_scale", Self::up_scale_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(), 16)?;
        self.router.takes("router", Self::router_bytes(), 4)?;
        self.bias.takes("bias", Self::bias_bytes(), 4)?;
        self.both.takes("both", Self::both_bytes(), 16)?;
        self.logits.takes("logits", Self::logits_bytes(), 4)?;
        self.probs.takes("probs", Self::probs_bytes(), 4)?;
        self.perm.takes("perm", Self::perm_bytes(), 4)?;
        self.ids.takes("ids", Self::ids_bytes(), 4)?;
        self.off.takes("off", Self::off_bytes(), 4)?;
        self.count.takes("count", Self::count_bytes(), 4)?;
        range("late", &[self.late], 0..=5)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(), 16))?;
        self.half.map_or(Ok(()), |spot| spot.takes("half", Self::half_bytes(), 256))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.late), 16))?;
        self.mix.map_or(Ok(()), |spot| spot.takes("mix", Self::mix_bytes(self.late), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes()))),
            Some((Use::In, "gate_scale", self.gate_scale.first(Self::gate_scale_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            Some((Use::In, "up_scale", self.up_scale.first(Self::up_scale_bytes()))),
            Some((Use::In, "input", self.input.first(Self::input_bytes()))),
            Some((Use::In, "router", self.router.first(Self::router_bytes()))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes()))),
            Some((Use::Out, "both", self.both.first(Self::both_bytes()))),
            Some((Use::Out, "logits", self.logits.first(Self::logits_bytes()))),
            Some((Use::Out, "probs", self.probs.first(Self::probs_bytes()))),
            Some((Use::Out, "perm", self.perm.first(Self::perm_bytes()))),
            Some((Use::Out, "ids", self.ids.first(Self::ids_bytes()))),
            Some((Use::Out, "off", self.off.first(Self::off_bytes()))),
            Some((Use::InOut, "count", self.count.first(Self::count_bytes()))),
            self.sums.map(|spot| (Use::In, "sums", spot.first(Self::sums_bytes()))),
            self.half.map(|spot| (Use::In, "half", spot.first(Self::half_bytes()))),
            self.pre.map(|spot| (Use::Out, "pre", spot.first(Self::pre_bytes(self.late)))),
            self.mix.map(|spot| (Use::Out, "mix", spot.first(Self::mix_bytes(self.late)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkOpen> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkOpen {
            gate: ground.address(self.gate)?,
            gate_scale: ground.address(self.gate_scale)?,
            up: ground.address(self.up)?,
            up_scale: ground.address(self.up_scale)?,
            input: ground.address(self.input)?,
            router: ground.address(self.router)?,
            bias: ground.address(self.bias)?,
            both: ground.address(self.both)?,
            logits: ground.address(self.logits)?,
            probs: ground.address(self.probs)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            off: ground.address(self.off)?,
            count: ground.address(self.count)?,
            late: self.late,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            half: self.half.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: self.mix.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_open)(&raw, queue) }, of.why)
    }
}

/// Route 10, 15, or 20 multi-chat guesses and project shared gate/up in one launch, grouping shared experts across chats
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkOpenMany {
    /// 10..=20
    pub rows: i32,
    /// read: u8 [18][320][32][16], at a multiple of 16
    pub gate: Spot,
    /// read: u8 [18][160], at a multiple of 16
    pub gate_scale: Spot,
    /// read: u8 [18][320][32][16], at a multiple of 16
    pub up: Spot,
    /// read: u8 [18][160], at a multiple of 16
    pub up_scale: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub input: Spot,
    /// read: f32 [128][5120], at a multiple of 4
    pub router: Spot,
    /// read: f32 [128], at a multiple of 4
    pub bias: Spot,
    /// written: half [rows][1152], at a multiple of 16
    pub both: Spot,
    /// written: f32 [rows][128], at a multiple of 4
    pub logits: Spot,
    /// written: f32 [rows][3], at a multiple of 4
    pub probs: Spot,
    /// written: i32 [rows * 3], at a multiple of 4
    pub perm: Spot,
    /// written: i32 [rows * 3], at a multiple of 4
    pub ids: Spot,
    /// written: i32 [(rows * 3) + 1], at a multiple of 4
    pub off: Spot,
    /// read and written: i32 [1], at a multiple of 4
    pub count: Spot,
    /// 0..=20
    pub late: i32,
    /// read: f32 [rows][80][32], at a multiple of 16; may be missing
    pub sums: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing
    pub half: Option<Spot>,
    /// written: f32 [late][4], at a multiple of 16; may be missing
    pub pre: Option<Spot>,
    /// written: f32 [late][20], at a multiple of 16; may be missing
    pub mix: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkOpenMany {
    rows: i32,
    gate: u64,
    gate_scale: u64,
    up: u64,
    up_scale: u64,
    input: u64,
    router: u64,
    bias: u64,
    both: u64,
    logits: u64,
    probs: u64,
    perm: u64,
    ids: u64,
    off: u64,
    count: u64,
    late: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawSparkOpenMany>() == 160 && std::mem::offset_of!(RawSparkOpenMany, mix) == 152);

impl SparkOpenMany {
    pub const NAME: &'static str = "draft_spark_open_many";

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(8, &[whole(18), whole(320), whole(32), whole(16)])
    }

    /// So many bytes `gate_scale` has; none if the numbers make no size.
    pub fn gate_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(18), whole(160)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(18), whole(320), whole(32), whole(16)])
    }

    /// So many bytes `up_scale` has; none if the numbers make no size.
    pub fn up_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(18), whole(160)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `router` has; none if the numbers make no size.
    pub fn router_bytes() -> Option<u64> {
        bytes(32, &[whole(128), whole(5120)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(128)])
    }

    /// So many bytes `both` has; none if the numbers make no size.
    pub fn both_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1152)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(128)])
    }

    /// So many bytes `probs` has; none if the numbers make no size.
    pub fn probs_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(3)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(3))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(3))])
    }

    /// So many bytes `off` has; none if the numbers make no size.
    pub fn off_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(3)), whole(1))])
    }

    /// So many bytes `count` has; none if the numbers make no size.
    pub fn count_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(80), whole(32)])
    }

    /// So many bytes `half` has; none if the numbers make no size.
    pub fn half_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 10..=20)?;
        self.gate.takes("gate", Self::gate_bytes(), 16)?;
        self.gate_scale.takes("gate_scale", Self::gate_scale_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.up_scale.takes("up_scale", Self::up_scale_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.router.takes("router", Self::router_bytes(), 4)?;
        self.bias.takes("bias", Self::bias_bytes(), 4)?;
        self.both.takes("both", Self::both_bytes(self.rows), 16)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 4)?;
        self.probs.takes("probs", Self::probs_bytes(self.rows), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.off.takes("off", Self::off_bytes(self.rows), 4)?;
        self.count.takes("count", Self::count_bytes(), 4)?;
        range("late", &[self.late], 0..=20)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(self.rows), 16))?;
        self.half.map_or(Ok(()), |spot| spot.takes("half", Self::half_bytes(), 256))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.late), 16))?;
        self.mix.map_or(Ok(()), |spot| spot.takes("mix", Self::mix_bytes(self.late), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "gate", self.gate.first(Self::gate_bytes()))),
            Some((Use::In, "gate_scale", self.gate_scale.first(Self::gate_scale_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            Some((Use::In, "up_scale", self.up_scale.first(Self::up_scale_bytes()))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows)))),
            Some((Use::In, "router", self.router.first(Self::router_bytes()))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes()))),
            Some((Use::Out, "both", self.both.first(Self::both_bytes(self.rows)))),
            Some((Use::Out, "logits", self.logits.first(Self::logits_bytes(self.rows)))),
            Some((Use::Out, "probs", self.probs.first(Self::probs_bytes(self.rows)))),
            Some((Use::Out, "perm", self.perm.first(Self::perm_bytes(self.rows)))),
            Some((Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::Out, "off", self.off.first(Self::off_bytes(self.rows)))),
            Some((Use::InOut, "count", self.count.first(Self::count_bytes()))),
            self.sums.map(|spot| (Use::In, "sums", spot.first(Self::sums_bytes(self.rows)))),
            self.half.map(|spot| (Use::In, "half", spot.first(Self::half_bytes()))),
            self.pre.map(|spot| (Use::Out, "pre", spot.first(Self::pre_bytes(self.late)))),
            self.mix.map(|spot| (Use::Out, "mix", spot.first(Self::mix_bytes(self.late)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkOpenMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkOpenMany {
            rows: self.rows,
            gate: ground.address(self.gate)?,
            gate_scale: ground.address(self.gate_scale)?,
            up: ground.address(self.up)?,
            up_scale: ground.address(self.up_scale)?,
            input: ground.address(self.input)?,
            router: ground.address(self.router)?,
            bias: ground.address(self.bias)?,
            both: ground.address(self.both)?,
            logits: ground.address(self.logits)?,
            probs: ground.address(self.probs)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            off: ground.address(self.off)?,
            count: ground.address(self.count)?,
            late: self.late,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            half: self.half.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: self.mix.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_open_many)(&raw, queue) }, of.why)
    }
}

/// Gate and up of the routed experts, a block 32 outputs of one expert for the routes that chose it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkUp {
    /// 1..=128
    pub experts: i32,
    /// read: half [5][5120], at a multiple of 16
    pub input: Spot,
    /// read: u8 [experts][1152][2560], at a multiple of 8
    pub codes: Spot,
    /// read: u8 [experts][1152][160], at a multiple of 16
    pub scales: Spot,
    /// read: i32 [15], at a multiple of 4
    pub perm: Spot,
    /// read: i32 [15], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [16], at a multiple of 4
    pub off: Spot,
    /// written: half [15][1152], at a multiple of 4
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkUp {
    experts: i32,
    input: u64,
    codes: u64,
    scales: u64,
    perm: u64,
    ids: u64,
    off: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSparkUp>() == 64 && std::mem::offset_of!(RawSparkUp, output) == 56);

impl SparkUp {
    pub const NAME: &'static str = "draft_spark_up";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(5120)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(experts: i32) -> Option<u64> {
        bytes(8, &[whole(experts), whole(1152), whole(2560)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(experts: i32) -> Option<u64> {
        bytes(8, &[whole(experts), whole(1152), whole(160)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes() -> Option<u64> {
        bytes(32, &[whole(15)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes() -> Option<u64> {
        bytes(32, &[whole(15)])
    }

    /// So many bytes `off` has; none if the numbers make no size.
    pub fn off_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(15), whole(1152)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("experts", &[self.experts], 1..=128)?;
        self.input.takes("input", Self::input_bytes(), 16)?;
        self.codes.takes("codes", Self::codes_bytes(self.experts), 8)?;
        self.scales.takes("scales", Self::scales_bytes(self.experts), 16)?;
        self.perm.takes("perm", Self::perm_bytes(), 4)?;
        self.ids.takes("ids", Self::ids_bytes(), 4)?;
        self.off.takes("off", Self::off_bytes(), 4)?;
        self.output.takes("output", Self::output_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes())),
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.experts))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.experts))),
            (Use::In, "perm", self.perm.first(Self::perm_bytes())),
            (Use::In, "ids", self.ids.first(Self::ids_bytes())),
            (Use::In, "off", self.off.first(Self::off_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkUp> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkUp {
            experts: self.experts,
            input: ground.address(self.input)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            off: ground.address(self.off)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_up)(&raw, queue) }, of.why)
    }
}

/// Gate and up of routed experts for 10, 15, or 20 multi-chat guesses, reading each chosen expert once
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkUpMany {
    /// 10..=20
    pub rows: i32,
    /// 1..=128
    pub experts: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub input: Spot,
    /// read: u8 [experts][1152][2560], at a multiple of 8
    pub codes: Spot,
    /// read: u8 [experts][1152][160], at a multiple of 16
    pub scales: Spot,
    /// read: i32 [rows * 3], at a multiple of 4
    pub perm: Spot,
    /// read: i32 [rows * 3], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [(rows * 3) + 1], at a multiple of 4
    pub off: Spot,
    /// written: half [rows * 3][1152], at a multiple of 4
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkUpMany {
    rows: i32,
    experts: i32,
    input: u64,
    codes: u64,
    scales: u64,
    perm: u64,
    ids: u64,
    off: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSparkUpMany>() == 64 && std::mem::offset_of!(RawSparkUpMany, output) == 56);

impl SparkUpMany {
    pub const NAME: &'static str = "draft_spark_up_many";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(experts: i32) -> Option<u64> {
        bytes(8, &[whole(experts), whole(1152), whole(2560)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(experts: i32) -> Option<u64> {
        bytes(8, &[whole(experts), whole(1152), whole(160)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(3))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(3))])
    }

    /// So many bytes `off` has; none if the numbers make no size.
    pub fn off_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(3)), whole(1))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(3)), whole(1152)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 10..=20)?;
        range("experts", &[self.experts], 1..=128)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.codes.takes("codes", Self::codes_bytes(self.experts), 8)?;
        self.scales.takes("scales", Self::scales_bytes(self.experts), 16)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.off.takes("off", Self::off_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.experts))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.experts))),
            (Use::In, "perm", self.perm.first(Self::perm_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "off", self.off.first(Self::off_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkUpMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkUpMany {
            rows: self.rows,
            experts: self.experts,
            input: ground.address(self.input)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            off: ground.address(self.off)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_up_many)(&raw, queue) }, of.why)
    }
}

/// The gated products of twenty rows, then the second matrices of the routed and of the shared expert
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkDown {
    /// 1..=128
    pub experts: i32,
    /// read: half [20][1152], at a multiple of 4. spark_up's fifteen rows, then the five of spark_open
    pub both: Spot,
    /// read: f32 [5][3], at a multiple of 4. inside the product; the shared expert has 1
    pub probs: Spot,
    /// read: i32 [15], at a multiple of 4
    pub perm: Spot,
    /// read: i32 [15], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [16], at a multiple of 4
    pub off: Spot,
    /// read: u8 [experts][5120][288], at a multiple of 8
    pub codes: Spot,
    /// read: u8 [experts][5120][18], at a multiple of 16
    pub scales: Spot,
    /// read: u8 [160][36][32][16], at a multiple of 16
    pub shared: Spot,
    /// read: u8 [160][18], at a multiple of 16
    pub shared_scale: Spot,
    /// written: half [20][5120], at a multiple of 4
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkDown {
    experts: i32,
    both: u64,
    probs: u64,
    perm: u64,
    ids: u64,
    off: u64,
    codes: u64,
    scales: u64,
    shared: u64,
    shared_scale: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSparkDown>() == 88 && std::mem::offset_of!(RawSparkDown, output) == 80);

impl SparkDown {
    pub const NAME: &'static str = "draft_spark_down";

    /// So many bytes `both` has; none if the numbers make no size.
    pub fn both_bytes() -> Option<u64> {
        bytes(16, &[whole(20), whole(1152)])
    }

    /// So many bytes `probs` has; none if the numbers make no size.
    pub fn probs_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(3)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes() -> Option<u64> {
        bytes(32, &[whole(15)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes() -> Option<u64> {
        bytes(32, &[whole(15)])
    }

    /// So many bytes `off` has; none if the numbers make no size.
    pub fn off_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(experts: i32) -> Option<u64> {
        bytes(8, &[whole(experts), whole(5120), whole(288)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(experts: i32) -> Option<u64> {
        bytes(8, &[whole(experts), whole(5120), whole(18)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes() -> Option<u64> {
        bytes(8, &[whole(160), whole(36), whole(32), whole(16)])
    }

    /// So many bytes `shared_scale` has; none if the numbers make no size.
    pub fn shared_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(160), whole(18)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(20), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("experts", &[self.experts], 1..=128)?;
        self.both.takes("both", Self::both_bytes(), 4)?;
        self.probs.takes("probs", Self::probs_bytes(), 4)?;
        self.perm.takes("perm", Self::perm_bytes(), 4)?;
        self.ids.takes("ids", Self::ids_bytes(), 4)?;
        self.off.takes("off", Self::off_bytes(), 4)?;
        self.codes.takes("codes", Self::codes_bytes(self.experts), 8)?;
        self.scales.takes("scales", Self::scales_bytes(self.experts), 16)?;
        self.shared.takes("shared", Self::shared_bytes(), 16)?;
        self.shared_scale.takes("shared_scale", Self::shared_scale_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "both", self.both.first(Self::both_bytes())),
            (Use::In, "probs", self.probs.first(Self::probs_bytes())),
            (Use::In, "perm", self.perm.first(Self::perm_bytes())),
            (Use::In, "ids", self.ids.first(Self::ids_bytes())),
            (Use::In, "off", self.off.first(Self::off_bytes())),
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.experts))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.experts))),
            (Use::In, "shared", self.shared.first(Self::shared_bytes())),
            (Use::In, "shared_scale", self.shared_scale.first(Self::shared_scale_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkDown> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkDown {
            experts: self.experts,
            both: ground.address(self.both)?,
            probs: ground.address(self.probs)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            off: ground.address(self.off)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            shared: ground.address(self.shared)?,
            shared_scale: ground.address(self.shared_scale)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_down)(&raw, queue) }, of.why)
    }
}

/// Multi-chat routed + shared down projection for 10, 15, or 20 guesses, reading each chosen expert once into per-chat [chat][20][5120] output
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkDownMany {
    /// 10..=20
    pub rows: i32,
    /// 1..=128
    pub experts: i32,
    /// read: half [rows * 4][1152], at a multiple of 4. spark_up_many's 3*rows rows, then spark_open_many's rows rows
    pub both: Spot,
    /// read: f32 [rows][3], at a multiple of 4
    pub probs: Spot,
    /// read: i32 [rows * 3], at a multiple of 4
    pub perm: Spot,
    /// read: i32 [rows * 3], at a multiple of 4
    pub ids: Spot,
    /// read: i32 [(rows * 3) + 1], at a multiple of 4
    pub off: Spot,
    /// read: u8 [experts][5120][288], at a multiple of 8
    pub codes: Spot,
    /// read: u8 [experts][5120][18], at a multiple of 16
    pub scales: Spot,
    /// read: u8 [160][36][32][16], at a multiple of 16
    pub shared: Spot,
    /// read: u8 [160][18], at a multiple of 16
    pub shared_scale: Spot,
    /// written: half [rows * 4][5120], at a multiple of 4
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkDownMany {
    rows: i32,
    experts: i32,
    both: u64,
    probs: u64,
    perm: u64,
    ids: u64,
    off: u64,
    codes: u64,
    scales: u64,
    shared: u64,
    shared_scale: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSparkDownMany>() == 88 && std::mem::offset_of!(RawSparkDownMany, output) == 80);

impl SparkDownMany {
    pub const NAME: &'static str = "draft_spark_down_many";

    /// So many bytes `both` has; none if the numbers make no size.
    pub fn both_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(4)), whole(1152)])
    }

    /// So many bytes `probs` has; none if the numbers make no size.
    pub fn probs_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(3)])
    }

    /// So many bytes `perm` has; none if the numbers make no size.
    pub fn perm_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(3))])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(rows), whole(3))])
    }

    /// So many bytes `off` has; none if the numbers make no size.
    pub fn off_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(3)), whole(1))])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(experts: i32) -> Option<u64> {
        bytes(8, &[whole(experts), whole(5120), whole(288)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(experts: i32) -> Option<u64> {
        bytes(8, &[whole(experts), whole(5120), whole(18)])
    }

    /// So many bytes `shared` has; none if the numbers make no size.
    pub fn shared_bytes() -> Option<u64> {
        bytes(8, &[whole(160), whole(36), whole(32), whole(16)])
    }

    /// So many bytes `shared_scale` has; none if the numbers make no size.
    pub fn shared_scale_bytes() -> Option<u64> {
        bytes(8, &[whole(160), whole(18)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(4)), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 10..=20)?;
        range("experts", &[self.experts], 1..=128)?;
        self.both.takes("both", Self::both_bytes(self.rows), 4)?;
        self.probs.takes("probs", Self::probs_bytes(self.rows), 4)?;
        self.perm.takes("perm", Self::perm_bytes(self.rows), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.off.takes("off", Self::off_bytes(self.rows), 4)?;
        self.codes.takes("codes", Self::codes_bytes(self.experts), 8)?;
        self.scales.takes("scales", Self::scales_bytes(self.experts), 16)?;
        self.shared.takes("shared", Self::shared_bytes(), 16)?;
        self.shared_scale.takes("shared_scale", Self::shared_scale_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "both", self.both.first(Self::both_bytes(self.rows))),
            (Use::In, "probs", self.probs.first(Self::probs_bytes(self.rows))),
            (Use::In, "perm", self.perm.first(Self::perm_bytes(self.rows))),
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "off", self.off.first(Self::off_bytes(self.rows))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.experts))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.experts))),
            (Use::In, "shared", self.shared.first(Self::shared_bytes())),
            (Use::In, "shared_scale", self.shared_scale.first(Self::shared_scale_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkDownMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkDownMany {
            rows: self.rows,
            experts: self.experts,
            both: ground.address(self.both)?,
            probs: ground.address(self.probs)?,
            perm: ground.address(self.perm)?,
            ids: ground.address(self.ids)?,
            off: ground.address(self.off)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            shared: ground.address(self.shared)?,
            shared_scale: ground.address(self.shared_scale)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_down_many)(&raw, queue) }, of.why)
    }
}

/// The sum over four cards, the streams, the next half's normalized input and what its coefficients come from; or the end of the guesses
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkSettle {
    /// 0..=3
    pub rank: i32,
    /// read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault
    pub status: Spot,
    /// read and written: u8 [819200], at a multiple of 16. all bytes 0x7f once
    pub box0: Spot,
    /// read and written: u8 [819200], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [819200], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [819200], at a multiple of 16
    pub box3: Spot,
    /// read: half [5][5120], at a multiple of 4; may be missing. the attention's, or
    pub part: Option<Spot>,
    /// read: half [20][5120], at a multiple of 4; may be missing. what spark_down leaves
    pub routes: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing. the next half's fn, scales, bases and norm; without it the guesses end here
    pub next: Option<Spot>,
    /// read and written: f32 [5][4][5120], at a multiple of 8. the last step leaves it as it was
    pub wide: Spot,
    /// read: f32 [5][20], at a multiple of 16. of the half that ends: four gains, then the transport
    pub mix: Spot,
    /// read: f32 [5][4], at a multiple of 16. how the next half reads the streams
    pub pre: Spot,
    /// written: half [5][5120], at a multiple of 4; may be missing
    pub hidden: Option<Spot>,
    /// written: f32 [5][5120], at a multiple of 8; may be missing. with no next half: the rows collapsed
    pub flat: Option<Spot>,
    /// written: f32 [5][80][32], at a multiple of 16; may be missing. for the coefficients that come after this half's: spark_attend or spark_open
    pub sums: Option<Spot>,
    /// read and written: u32 [50][64], at a multiple of 32. zero once: the rows' squares, eight in every 256 bytes; their sign says in which launch they were written
    pub told: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkSettle {
    rank: i32,
    status: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    part: u64,
    routes: u64,
    next: u64,
    wide: u64,
    mix: u64,
    pre: u64,
    hidden: u64,
    flat: u64,
    sums: u64,
    told: u64,
}
const _: () = assert!(size_of::<RawSparkSettle>() == 128 && std::mem::offset_of!(RawSparkSettle, told) == 120);

impl SparkSettle {
    pub const NAME: &'static str = "draft_spark_settle";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(819200)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(819200)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(819200)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(819200)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(5120)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes() -> Option<u64> {
        bytes(16, &[whole(20), whole(5120)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(4), whole(5120)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(4)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes() -> Option<u64> {
        bytes(16, &[whole(5), whole(5120)])
    }

    /// So many bytes `flat` has; none if the numbers make no size.
    pub fn flat_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(80), whole(32)])
    }

    /// So many bytes `told` has; none if the numbers make no size.
    pub fn told_bytes() -> Option<u64> {
        bytes(32, &[whole(50), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        self.part.map_or(Ok(()), |spot| spot.takes("part", Self::part_bytes(), 4))?;
        self.routes.map_or(Ok(()), |spot| spot.takes("routes", Self::routes_bytes(), 4))?;
        self.next.map_or(Ok(()), |spot| spot.takes("next", Self::next_bytes(), 256))?;
        self.wide.takes("wide", Self::wide_bytes(), 8)?;
        self.mix.takes("mix", Self::mix_bytes(), 16)?;
        self.pre.takes("pre", Self::pre_bytes(), 16)?;
        self.hidden.map_or(Ok(()), |spot| spot.takes("hidden", Self::hidden_bytes(), 4))?;
        self.flat.map_or(Ok(()), |spot| spot.takes("flat", Self::flat_bytes(), 8))?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(), 16))?;
        self.told.takes("told", Self::told_bytes(), 32)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes()))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes()))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes()))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes()))),
            self.part.map(|spot| (Use::In, "part", spot.first(Self::part_bytes()))),
            self.routes.map(|spot| (Use::In, "routes", spot.first(Self::routes_bytes()))),
            self.next.map(|spot| (Use::In, "next", spot.first(Self::next_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes()))),
            Some((Use::In, "mix", self.mix.first(Self::mix_bytes()))),
            Some((Use::In, "pre", self.pre.first(Self::pre_bytes()))),
            self.hidden.map(|spot| (Use::Out, "hidden", spot.first(Self::hidden_bytes()))),
            self.flat.map(|spot| (Use::Out, "flat", spot.first(Self::flat_bytes()))),
            self.sums.map(|spot| (Use::Out, "sums", spot.first(Self::sums_bytes()))),
            Some((Use::InOut, "told", self.told.first(Self::told_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkSettle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkSettle {
            rank: self.rank,
            status: ground.address(self.status)?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            part: self.part.map_or(Ok(0), |spot| ground.address(spot))?,
            routes: self.routes.map_or(Ok(0), |spot| ground.address(spot))?,
            next: self.next.map_or(Ok(0), |spot| ground.address(spot))?,
            wide: ground.address(self.wide)?,
            mix: ground.address(self.mix)?,
            pre: ground.address(self.pre)?,
            hidden: self.hidden.map_or(Ok(0), |spot| ground.address(spot))?,
            flat: self.flat.map_or(Ok(0), |spot| ground.address(spot))?,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            told: ground.address(self.told)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_settle)(&raw, queue) }, of.why)
    }
}

/// Multi-chat drafter settle (10, 15, or 20 rows across 2..=4 chats) in one four-card exchange
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkSettleMany {
    /// 0..=3
    pub rank: i32,
    /// 10..=20. 5 * chats (10, 15, or 20)
    pub rows: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub status: Spot,
    /// read and written: u8 [3276800], at a multiple of 16. all bytes 0x7f once: 2 banks * 4 cards * 20 * 5120 * 4
    pub box0: Spot,
    /// read and written: u8 [3276800], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [3276800], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [3276800], at a multiple of 16
    pub box3: Spot,
    /// read: half [rows][5120], at a multiple of 4; may be missing
    pub part: Option<Spot>,
    /// read: half [rows * 4][5120], at a multiple of 4; may be missing. per chat: 15 routed rows then 5 shared rows
    pub routes: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing
    pub next: Option<Spot>,
    /// read and written: f32 [rows][4][5120], at a multiple of 8
    pub wide: Spot,
    /// read: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: half [rows][5120], at a multiple of 4; may be missing
    pub hidden: Option<Spot>,
    /// written: f32 [rows][5120], at a multiple of 8; may be missing
    pub flat: Option<Spot>,
    /// written: f32 [rows][80][32], at a multiple of 16; may be missing
    pub sums: Option<Spot>,
    /// read and written: u32 [200][64], at a multiple of 32. zero once: 20 rows * 80 strips spaced by apart()
    pub told: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkSettleMany {
    rank: i32,
    rows: i32,
    status: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    part: u64,
    routes: u64,
    next: u64,
    wide: u64,
    mix: u64,
    pre: u64,
    hidden: u64,
    flat: u64,
    sums: u64,
    told: u64,
}
const _: () = assert!(size_of::<RawSparkSettleMany>() == 128 && std::mem::offset_of!(RawSparkSettleMany, told) == 120);

impl SparkSettleMany {
    pub const NAME: &'static str = "draft_spark_settle_many";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(3276800)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(3276800)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(3276800)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(3276800)])
    }

    /// So many bytes `part` has; none if the numbers make no size.
    pub fn part_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `routes` has; none if the numbers make no size.
    pub fn routes_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(rows), whole(4)), whole(5120)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `flat` has; none if the numbers make no size.
    pub fn flat_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(5120)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(80), whole(32)])
    }

    /// So many bytes `told` has; none if the numbers make no size.
    pub fn told_bytes() -> Option<u64> {
        bytes(32, &[whole(200), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 10..=20)?;
        self.status.takes("status", Self::status_bytes(), 16)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        self.part.map_or(Ok(()), |spot| spot.takes("part", Self::part_bytes(self.rows), 4))?;
        self.routes.map_or(Ok(()), |spot| spot.takes("routes", Self::routes_bytes(self.rows), 4))?;
        self.next.map_or(Ok(()), |spot| spot.takes("next", Self::next_bytes(), 256))?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 8)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.hidden.map_or(Ok(()), |spot| spot.takes("hidden", Self::hidden_bytes(self.rows), 4))?;
        self.flat.map_or(Ok(()), |spot| spot.takes("flat", Self::flat_bytes(self.rows), 8))?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(self.rows), 16))?;
        self.told.takes("told", Self::told_bytes(), 32)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes()))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes()))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes()))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes()))),
            self.part.map(|spot| (Use::In, "part", spot.first(Self::part_bytes(self.rows)))),
            self.routes.map(|spot| (Use::In, "routes", spot.first(Self::routes_bytes(self.rows)))),
            self.next.map(|spot| (Use::In, "next", spot.first(Self::next_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows)))),
            Some((Use::In, "pre", self.pre.first(Self::pre_bytes(self.rows)))),
            self.hidden.map(|spot| (Use::Out, "hidden", spot.first(Self::hidden_bytes(self.rows)))),
            self.flat.map(|spot| (Use::Out, "flat", spot.first(Self::flat_bytes(self.rows)))),
            self.sums.map(|spot| (Use::Out, "sums", spot.first(Self::sums_bytes(self.rows)))),
            Some((Use::InOut, "told", self.told.first(Self::told_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkSettleMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkSettleMany {
            rank: self.rank,
            rows: self.rows,
            status: ground.address(self.status)?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            part: self.part.map_or(Ok(0), |spot| ground.address(spot))?,
            routes: self.routes.map_or(Ok(0), |spot| ground.address(spot))?,
            next: self.next.map_or(Ok(0), |spot| ground.address(spot))?,
            wide: ground.address(self.wide)?,
            mix: ground.address(self.mix)?,
            pre: ground.address(self.pre)?,
            hidden: self.hidden.map_or(Ok(0), |spot| ground.address(spot))?,
            flat: self.flat.map_or(Ok(0), |spot| ground.address(spot))?,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            told: ground.address(self.told)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_settle_many)(&raw, queue) }, of.why)
    }
}

/// Target verification, greedy or keyed sampling, longest matching prefix and bonus
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verify {
    /// 1..=6
    pub rows: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: i32 [4], at a multiple of 4. key lo/hi, temperature f32 (0 greedy), row_cost f32
    pub dice: Spot,
    /// read: f32 [rows][4][5120], at a multiple of 4. only final row for read
    pub wide: Spot,
    /// read: f32 [rows][4], at a multiple of 4
    pub pre: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub words: Spot,
    /// read: u8 [5120][2], at a multiple of 16
    pub norm: Spot,
    /// read: u8 [129280][5120][2], at a multiple of 16
    pub head: Spot,
    /// work space: f32 [rows][129280], at a multiple of 4
    pub logits: Spot,
    /// written: i32 [14], at a multiple of 4. piece lo/hi, count, target[6], next[5]
    pub report: Spot,
    /// written: i32 [8], at a multiple of 4. copy meta, first += input-count - rows + accepted, count=5
    pub next: Spot,
    /// written: i32 [5], at a multiple of 4. last accepted target, four times 128799
    pub noise: Spot,
}

#[repr(C)]
pub(crate) struct RawVerify {
    rows: i32,
    meta: u64,
    dice: u64,
    wide: u64,
    pre: u64,
    words: u64,
    norm: u64,
    head: u64,
    logits: u64,
    report: u64,
    next: u64,
    noise: u64,
}
const _: () = assert!(size_of::<RawVerify>() == 96 && std::mem::offset_of!(RawVerify, noise) == 88);

impl Verify {
    pub const NAME: &'static str = "draft_verify";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `dice` has; none if the numbers make no size.
    pub fn dice_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `words` has; none if the numbers make no size.
    pub fn words_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(8, &[whole(5120), whole(2)])
    }

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(8, &[whole(129280), whole(5120), whole(2)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(129280)])
    }

    /// So many bytes `report` has; none if the numbers make no size.
    pub fn report_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `noise` has; none if the numbers make no size.
    pub fn noise_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.dice.takes("dice", Self::dice_bytes(), 4)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 4)?;
        self.words.takes("words", Self::words_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.head.takes("head", Self::head_bytes(), 16)?;
        self.logits.takes("logits", Self::logits_bytes(self.rows), 4)?;
        self.report.takes("report", Self::report_bytes(), 4)?;
        self.next.takes("next", Self::next_bytes(), 4)?;
        self.noise.takes("noise", Self::noise_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "dice", self.dice.first(Self::dice_bytes())),
            (Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::In, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::In, "words", self.words.first(Self::words_bytes(self.rows))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "head", self.head.first(Self::head_bytes())),
            (Use::Work, "logits", self.logits.first(Self::logits_bytes(self.rows))),
            (Use::Out, "report", self.report.first(Self::report_bytes())),
            (Use::Out, "next", self.next.first(Self::next_bytes())),
            (Use::Out, "noise", self.noise.first(Self::noise_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawVerify> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawVerify {
            rows: self.rows,
            meta: ground.address(self.meta)?,
            dice: ground.address(self.dice)?,
            wide: ground.address(self.wide)?,
            pre: ground.address(self.pre)?,
            words: ground.address(self.words)?,
            norm: ground.address(self.norm)?,
            head: ground.address(self.head)?,
            logits: ground.address(self.logits)?,
            report: ground.address(self.report)?,
            next: ground.address(self.next)?,
            noise: ground.address(self.noise)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.verify)(&raw, queue) }, of.why)
    }
}

/// Append projected means of committed target inputs to a draft ring
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Context {
    /// 1..=4092
    pub rows: i32,
    /// 1..=90000000
    pub span: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing. exclude p >= next[1] when present
    pub next: Option<Spot>,
    /// read: u8 [span], at a multiple of 16. F main_proj[5120,15360], B main_norm[5120]
    pub matrix: Spot,
    /// 1..=3000000
    pub bytes_kv: i32,
    /// read: u8 [bytes_kv], at a multiple of 16. last two arrays of draft latent span
    pub projection: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub a: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub b: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub c: Spot,
    /// work space: half [rows][5120], at a multiple of 16
    pub temp: Spot,
    /// read and written: half [256][512], at a multiple of 16
    pub ring: Spot,
}

#[repr(C)]
pub(crate) struct RawContext {
    rows: i32,
    span: i32,
    meta: u64,
    next: u64,
    matrix: u64,
    bytes_kv: i32,
    projection: u64,
    a: u64,
    b: u64,
    c: u64,
    temp: u64,
    ring: u64,
}
const _: () = assert!(size_of::<RawContext>() == 88 && std::mem::offset_of!(RawContext, ring) == 80);

impl Context {
    pub const NAME: &'static str = "draft_context";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `projection` has; none if the numbers make no size.
    pub fn projection_bytes(bytes_kv: i32) -> Option<u64> {
        bytes(8, &[whole(bytes_kv)])
    }

    /// So many bytes `a` has; none if the numbers make no size.
    pub fn a_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `b` has; none if the numbers make no size.
    pub fn b_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `c` has; none if the numbers make no size.
    pub fn c_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `temp` has; none if the numbers make no size.
    pub fn temp_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("span", &[self.span], 1..=90000000)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.next.map_or(Ok(()), |spot| spot.takes("next", Self::next_bytes(), 4))?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        range("bytes_kv", &[self.bytes_kv], 1..=3000000)?;
        self.projection.takes("projection", Self::projection_bytes(self.bytes_kv), 16)?;
        self.a.takes("a", Self::a_bytes(self.rows), 16)?;
        self.b.takes("b", Self::b_bytes(self.rows), 16)?;
        self.c.takes("c", Self::c_bytes(self.rows), 16)?;
        self.temp.takes("temp", Self::temp_bytes(self.rows), 16)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            self.next.map(|spot| (Use::In, "next", spot.first(Self::next_bytes()))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span)))),
            Some((Use::In, "projection", self.projection.first(Self::projection_bytes(self.bytes_kv)))),
            Some((Use::In, "a", self.a.first(Self::a_bytes(self.rows)))),
            Some((Use::In, "b", self.b.first(Self::b_bytes(self.rows)))),
            Some((Use::In, "c", self.c.first(Self::c_bytes(self.rows)))),
            Some((Use::Work, "temp", self.temp.first(Self::temp_bytes(self.rows)))),
            Some((Use::InOut, "ring", self.ring.first(Self::ring_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawContext> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawContext {
            rows: self.rows,
            span: self.span,
            meta: ground.address(self.meta)?,
            next: self.next.map_or(Ok(0), |spot| ground.address(spot))?,
            matrix: ground.address(self.matrix)?,
            bytes_kv: self.bytes_kv,
            projection: ground.address(self.projection)?,
            a: ground.address(self.a)?,
            b: ground.address(self.b)?,
            c: ground.address(self.c)?,
            temp: ground.address(self.temp)?,
            ring: ground.address(self.ring)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.context)(&raw, queue) }, of.why)
    }
}

/// Five chained Markov draws after three draft blocks, greedy or keyed sampling
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Markov {
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: i32 [4], at a multiple of 4
    pub dice: Spot,
    /// read: f32 [5][4][5120], at a multiple of 4
    pub wide: Spot,
    /// read: f32 [5][4], at a multiple of 4
    pub pre: Spot,
    /// read: i32 [5], at a multiple of 4
    pub noise: Spot,
    /// read: u8 [129280][5120][2], at a multiple of 16
    pub head: Spot,
    /// 1..=140000000
    pub span: i32,
    /// read: u8 [span], at a multiple of 16. B norm[5120], embed[129280,256], markov[129280,256], confidence[1,5376]
    pub matrix: Spot,
    /// work space: f32 [5][129280], at a multiple of 4
    pub logits: Spot,
    /// read and written: i32 [14], at a multiple of 4
    pub report: Spot,
    /// written: f32 [5], at a multiple of 4
    pub confidence: Spot,
}

#[repr(C)]
pub(crate) struct RawMarkov {
    meta: u64,
    dice: u64,
    wide: u64,
    pre: u64,
    noise: u64,
    head: u64,
    span: i32,
    matrix: u64,
    logits: u64,
    report: u64,
    confidence: u64,
}
const _: () = assert!(size_of::<RawMarkov>() == 88 && std::mem::offset_of!(RawMarkov, confidence) == 80);

impl Markov {
    pub const NAME: &'static str = "draft_markov";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `dice` has; none if the numbers make no size.
    pub fn dice_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(4), whole(5120)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(4)])
    }

    /// So many bytes `noise` has; none if the numbers make no size.
    pub fn noise_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(8, &[whole(129280), whole(5120), whole(2)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes() -> Option<u64> {
        bytes(32, &[whole(5), whole(129280)])
    }

    /// So many bytes `report` has; none if the numbers make no size.
    pub fn report_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `confidence` has; none if the numbers make no size.
    pub fn confidence_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.dice.takes("dice", Self::dice_bytes(), 4)?;
        self.wide.takes("wide", Self::wide_bytes(), 4)?;
        self.pre.takes("pre", Self::pre_bytes(), 4)?;
        self.noise.takes("noise", Self::noise_bytes(), 4)?;
        self.head.takes("head", Self::head_bytes(), 16)?;
        range("span", &[self.span], 1..=140000000)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.logits.takes("logits", Self::logits_bytes(), 4)?;
        self.report.takes("report", Self::report_bytes(), 4)?;
        self.confidence.takes("confidence", Self::confidence_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "dice", self.dice.first(Self::dice_bytes())),
            (Use::In, "wide", self.wide.first(Self::wide_bytes())),
            (Use::In, "pre", self.pre.first(Self::pre_bytes())),
            (Use::In, "noise", self.noise.first(Self::noise_bytes())),
            (Use::In, "head", self.head.first(Self::head_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span))),
            (Use::Work, "logits", self.logits.first(Self::logits_bytes())),
            (Use::InOut, "report", self.report.first(Self::report_bytes())),
            (Use::Out, "confidence", self.confidence.first(Self::confidence_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawMarkov> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawMarkov {
            meta: ground.address(self.meta)?,
            dice: ground.address(self.dice)?,
            wide: ground.address(self.wide)?,
            pre: ground.address(self.pre)?,
            noise: ground.address(self.noise)?,
            head: ground.address(self.head)?,
            span: self.span,
            matrix: ground.address(self.matrix)?,
            logits: ground.address(self.logits)?,
            report: ground.address(self.report)?,
            confidence: ground.address(self.confidence)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.markov)(&raw, queue) }, of.why)
    }
}

/// Two groups of up to eight masks sharing a Qwen4 head shard
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenHead {
    /// 9..=16
    pub rows: i32,
    /// 62080..=248320
    pub columns: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][2048], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenHead {
    rows: i32,
    columns: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenHead>() == 32 && std::mem::offset_of!(RawQwenHead, output) == 24);

impl QwenHead {
    pub const NAME: &'static str = "draft_qwen_head";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(2048)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 9..=16)?;
        range("columns", &[self.columns], 62080..=248320)?;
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenHead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenHead {
            rows: self.rows,
            columns: self.columns,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_head)(&raw, queue) }, of.why)
    }
}

/// All five K,V projections of the confirmed rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenHistory {
    /// 1..=16
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: half [2][256][2048], at a multiple of 16
    pub layer0: Spot,
    /// read: half [2][256][2048], at a multiple of 16
    pub layer1: Spot,
    /// read: half [2][256][2048], at a multiple of 16
    pub layer2: Spot,
    /// read: half [2][256][2048], at a multiple of 16
    pub layer3: Spot,
    /// read: half [2][256][2048], at a multiple of 16
    pub layer4: Spot,
    /// written: half [5][2][rows][256], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenHistory {
    rows: i32,
    input: u64,
    layer0: u64,
    layer1: u64,
    layer2: u64,
    layer3: u64,
    layer4: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenHistory>() == 64 && std::mem::offset_of!(RawQwenHistory, output) == 56);

impl QwenHistory {
    pub const NAME: &'static str = "draft_qwen_history";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `layer0` has; none if the numbers make no size.
    pub fn layer0_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(256), whole(2048)])
    }

    /// So many bytes `layer1` has; none if the numbers make no size.
    pub fn layer1_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(256), whole(2048)])
    }

    /// So many bytes `layer2` has; none if the numbers make no size.
    pub fn layer2_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(256), whole(2048)])
    }

    /// So many bytes `layer3` has; none if the numbers make no size.
    pub fn layer3_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(256), whole(2048)])
    }

    /// So many bytes `layer4` has; none if the numbers make no size.
    pub fn layer4_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(256), whole(2048)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(5), whole(2), whole(rows), whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.layer0.takes("layer0", Self::layer0_bytes(), 16)?;
        self.layer1.takes("layer1", Self::layer1_bytes(), 16)?;
        self.layer2.takes("layer2", Self::layer2_bytes(), 16)?;
        self.layer3.takes("layer3", Self::layer3_bytes(), 16)?;
        self.layer4.takes("layer4", Self::layer4_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "layer0", self.layer0.first(Self::layer0_bytes())),
            (Use::In, "layer1", self.layer1.first(Self::layer1_bytes())),
            (Use::In, "layer2", self.layer2.first(Self::layer2_bytes())),
            (Use::In, "layer3", self.layer3.first(Self::layer3_bytes())),
            (Use::In, "layer4", self.layer4.first(Self::layer4_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenHistory> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenHistory {
            rows: self.rows,
            input: ground.address(self.input)?,
            layer0: ground.address(self.layer0)?,
            layer1: ground.address(self.layer1)?,
            layer2: ground.address(self.layer2)?,
            layer3: ground.address(self.layer3)?,
            layer4: ground.address(self.layer4)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_history)(&raw, queue) }, of.why)
    }
}

/// Raw Qwen4 anchor and mask embeddings, float residual and RMS
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseSeed {
    /// 2..=8
    pub rows: i32,
    /// read: i32 [1], at a multiple of 4
    pub anchor: Spot,
    /// read: half [248320][2048], at a multiple of 16
    pub table: Spot,
    /// read: half [2048], at a multiple of 16
    pub weight: Spot,
    /// written: f32 [rows][2048], at a multiple of 4
    pub past: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawDenseSeed {
    rows: i32,
    anchor: u64,
    table: u64,
    weight: u64,
    past: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawDenseSeed>() == 48 && std::mem::offset_of!(RawDenseSeed, output) == 40);

impl DenseSeed {
    pub const NAME: &'static str = "draft_dense_seed";

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(2048)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=8)?;
        self.anchor.takes("anchor", Self::anchor_bytes(), 4)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "anchor", self.anchor.first(Self::anchor_bytes())),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::Out, "past", self.past.first(Self::past_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDenseSeed> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDenseSeed {
            rows: self.rows,
            anchor: ground.address(self.anchor)?,
            table: ground.address(self.table)?,
            weight: ground.address(self.weight)?,
            past: ground.address(self.past)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.dense_seed)(&raw, queue) }, of.why)
    }
}

/// Add filtered update, round to BF16 and normalize
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseJoin {
    /// 2..=8
    pub rows: i32,
    pub scale: f32,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: half [2048], at a multiple of 16
    pub weight: Spot,
    /// read and written: f32 [rows][2048], at a multiple of 4
    pub past: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawDenseJoin {
    rows: i32,
    scale: f32,
    input: u64,
    weight: u64,
    past: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawDenseJoin>() == 40 && std::mem::offset_of!(RawDenseJoin, output) == 32);

impl DenseJoin {
    pub const NAME: &'static str = "draft_dense_join";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=8)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::InOut, "past", self.past.first(Self::past_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDenseJoin> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDenseJoin {
            rows: self.rows,
            scale: self.scale,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            past: ground.address(self.past)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.dense_join)(&raw, queue) }, of.why)
    }
}

/// Store accepted K and V by absolute position modulo 2056
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseKeep {
    /// 1..=2048
    pub rows: i32,
    /// read: i32 [1], at a multiple of 4
    pub first: Spot,
    /// read: i32 [rows], at a multiple of 4; may be missing
    pub path: Option<Spot>,
    /// read: f32 [rows][128], at a multiple of 4
    pub angles: Spot,
    /// read: half [128], at a multiple of 16
    pub weight: Spot,
    /// read: half [rows][256], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][256], at a multiple of 16
    pub v: Spot,
    /// read and written: half [2056][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [2056][256], at a multiple of 16
    pub values: Spot,
}

#[repr(C)]
pub(crate) struct RawDenseKeep {
    rows: i32,
    first: u64,
    path: u64,
    angles: u64,
    weight: u64,
    k: u64,
    v: u64,
    keys: u64,
    values: u64,
}
const _: () = assert!(size_of::<RawDenseKeep>() == 72 && std::mem::offset_of!(RawDenseKeep, values) == 64);

impl DenseKeep {
    pub const NAME: &'static str = "draft_dense_keep";

    /// So many bytes `first` has; none if the numbers make no size.
    pub fn first_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `path` has; none if the numbers make no size.
    pub fn path_bytes(rows: i32) -> Option<u64> {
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
    pub fn k_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(256)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(256)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes() -> Option<u64> {
        bytes(16, &[whole(2056), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes() -> Option<u64> {
        bytes(16, &[whole(2056), whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=2048)?;
        self.first.takes("first", Self::first_bytes(), 4)?;
        self.path.map_or(Ok(()), |spot| spot.takes("path", Self::path_bytes(self.rows), 4))?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows), 16)?;
        self.keys.takes("keys", Self::keys_bytes(), 16)?;
        self.values.takes("values", Self::values_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "first", self.first.first(Self::first_bytes()))),
            self.path.map(|spot| (Use::In, "path", spot.first(Self::path_bytes(self.rows)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes()))),
            Some((Use::In, "k", self.k.first(Self::k_bytes(self.rows)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.rows)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes()))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDenseKeep> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDenseKeep {
            rows: self.rows,
            first: ground.address(self.first)?,
            path: self.path.map_or(Ok(0), |spot| ground.address(spot))?,
            angles: ground.address(self.angles)?,
            weight: ground.address(self.weight)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.dense_keep)(&raw, queue) }, of.why)
    }
}

/// Store accepted K and V (four KV heads) by absolute position modulo 2056
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseKeepFour {
    /// 1..=2048
    pub rows: i32,
    /// read: i32 [1], at a multiple of 4
    pub first: Spot,
    /// read: i32 [rows], at a multiple of 4; may be missing
    pub path: Option<Spot>,
    /// read: f32 [rows][128], at a multiple of 4
    pub angles: Spot,
    /// read: half [128], at a multiple of 16
    pub weight: Spot,
    /// read: half [rows][512], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][512], at a multiple of 16
    pub v: Spot,
    /// read and written: half [2056][512], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [2056][512], at a multiple of 16
    pub values: Spot,
}

#[repr(C)]
pub(crate) struct RawDenseKeepFour {
    rows: i32,
    first: u64,
    path: u64,
    angles: u64,
    weight: u64,
    k: u64,
    v: u64,
    keys: u64,
    values: u64,
}
const _: () = assert!(size_of::<RawDenseKeepFour>() == 72 && std::mem::offset_of!(RawDenseKeepFour, values) == 64);

impl DenseKeepFour {
    pub const NAME: &'static str = "draft_dense_keep_four";

    /// So many bytes `first` has; none if the numbers make no size.
    pub fn first_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `path` has; none if the numbers make no size.
    pub fn path_bytes(rows: i32) -> Option<u64> {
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
    pub fn k_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes() -> Option<u64> {
        bytes(16, &[whole(2056), whole(512)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes() -> Option<u64> {
        bytes(16, &[whole(2056), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=2048)?;
        self.first.takes("first", Self::first_bytes(), 4)?;
        self.path.map_or(Ok(()), |spot| spot.takes("path", Self::path_bytes(self.rows), 4))?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows), 16)?;
        self.keys.takes("keys", Self::keys_bytes(), 16)?;
        self.values.takes("values", Self::values_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "first", self.first.first(Self::first_bytes()))),
            self.path.map(|spot| (Use::In, "path", spot.first(Self::path_bytes(self.rows)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes()))),
            Some((Use::In, "k", self.k.first(Self::k_bytes(self.rows)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.rows)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes()))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDenseKeepFour> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDenseKeepFour {
            rows: self.rows,
            first: ground.address(self.first)?,
            path: self.path.map_or(Ok(0), |spot| ground.address(spot))?,
            angles: ground.address(self.angles)?,
            weight: ground.address(self.weight)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.dense_keep_four)(&raw, queue) }, of.why)
    }
}

/// Causal IncoAI attention including the current noise key, GQA 16 to 2
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Causal {
    /// 2..=8
    pub rows: i32,
    /// read: i32 [1], at a multiple of 4
    pub first: Spot,
    /// read: i32 [1], at a multiple of 4; may be missing
    pub extra: Option<Spot>,
    /// read: half [2056][256], at a multiple of 16
    pub keys: Spot,
    /// read: half [2056][256], at a multiple of 16
    pub values: Spot,
    /// read: half [rows][2048], at a multiple of 16
    pub q: Spot,
    /// read: half [rows][256], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][256], at a multiple of 16
    pub v: Spot,
    /// work space: f32 [rows][16][32][130], at a multiple of 4
    pub sums: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawCausal {
    rows: i32,
    first: u64,
    extra: u64,
    keys: u64,
    values: u64,
    q: u64,
    k: u64,
    v: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawCausal>() == 80 && std::mem::offset_of!(RawCausal, output) == 72);

impl Causal {
    pub const NAME: &'static str = "draft_causal";

    /// So many bytes `first` has; none if the numbers make no size.
    pub fn first_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `extra` has; none if the numbers make no size.
    pub fn extra_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes() -> Option<u64> {
        bytes(16, &[whole(2056), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes() -> Option<u64> {
        bytes(16, &[whole(2056), whole(256)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(256)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(256)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16), whole(32), whole(130)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=8)?;
        self.first.takes("first", Self::first_bytes(), 4)?;
        self.extra.map_or(Ok(()), |spot| spot.takes("extra", Self::extra_bytes(), 4))?;
        self.keys.takes("keys", Self::keys_bytes(), 16)?;
        self.values.takes("values", Self::values_bytes(), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "first", self.first.first(Self::first_bytes()))),
            self.extra.map(|spot| (Use::In, "extra", spot.first(Self::extra_bytes()))),
            Some((Use::In, "keys", self.keys.first(Self::keys_bytes()))),
            Some((Use::In, "values", self.values.first(Self::values_bytes()))),
            Some((Use::In, "q", self.q.first(Self::q_bytes(self.rows)))),
            Some((Use::In, "k", self.k.first(Self::k_bytes(self.rows)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.rows)))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawCausal> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawCausal {
            rows: self.rows,
            first: ground.address(self.first)?,
            extra: self.extra.map_or(Ok(0), |spot| ground.address(spot))?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            q: ground.address(self.q)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.causal)(&raw, queue) }, of.why)
    }
}

/// What Qwen4's drafter keeps of up to sixteen rows, in one launch on each of four cards: for each of its five layers the key and the value of every row that this card's queries look at
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPast {
    /// 0..=3
    pub rank: i32,
    /// 1..=16
    pub rows: i32,
    /// 1..=64. chats that the card has room for
    pub slots: i32,
    /// 0..=63. the slot of each row's chat
    pub which: [i32; 16],
    /// 0..=15. which of its chat's rows it is
    pub nth: [i32; 16],
    /// 16..=1073741824. bytes from a slot's sheet to the next one's
    pub stride: i32,
    /// 0..=1073741820. where in a sheet stands the place of the chat's first row, i32
    pub first: i32,
    /// 0..=1073741820. the cosines and sines of its rows, f32 [rows][2][64]
    pub angles: i32,
    /// 0..=1073741820. keys and values, as qwen_block reads them
    pub ring: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post0: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post1: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post2: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post3: Spot,
    /// read and written: u8 [20736], at a multiple of 16
    pub work: Spot,
    /// read: half [rows][5][2048], at a multiple of 16
    pub taps: Spot,
    /// read: half [512][10240], at a multiple of 16. this card's quarter of the rows of fc
    pub matrix: Spot,
    /// read: half [2048], at a multiple of 16
    pub norm: Spot,
    /// read: u8 [147012096], at a multiple of 16. as for qwen_block
    pub layers: Spot,
    /// read and written: u8 [slots][stride], at a multiple of 16
    pub sheets: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPast {
    rank: i32,
    rows: i32,
    slots: i32,
    which: [i32; 16],
    nth: [i32; 16],
    stride: i32,
    first: i32,
    angles: i32,
    ring: i32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    work: u64,
    taps: u64,
    matrix: u64,
    norm: u64,
    layers: u64,
    sheets: u64,
}
const _: () = assert!(size_of::<RawQwenPast>() == 248 && std::mem::offset_of!(RawQwenPast, sheets) == 240);

impl QwenPast {
    pub const NAME: &'static str = "draft_qwen_past";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post0` has; none if the numbers make no size.
    pub fn post0_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `post1` has; none if the numbers make no size.
    pub fn post1_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `post2` has; none if the numbers make no size.
    pub fn post2_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `post3` has; none if the numbers make no size.
    pub fn post3_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(20736)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(10240)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `layers` has; none if the numbers make no size.
    pub fn layers_bytes() -> Option<u64> {
        bytes(8, &[whole(147012096)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("nth", &self.nth, 0..=15)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        range("first", &[self.first], 0..=1073741820)?;
        range("angles", &[self.angles], 0..=1073741820)?;
        range("ring", &[self.ring], 0..=1073741820)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.layers.takes("layers", Self::layers_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post0", self.post0.first(Self::post0_bytes())),
            (Use::InOut, "post1", self.post1.first(Self::post1_bytes())),
            (Use::InOut, "post2", self.post2.first(Self::post2_bytes())),
            (Use::InOut, "post3", self.post3.first(Self::post3_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "taps", self.taps.first(Self::taps_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "layers", self.layers.first(Self::layers_bytes())),
            (Use::InOut, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPast> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPast {
            rank: self.rank,
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            nth: self.nth,
            stride: self.stride,
            first: self.first,
            angles: self.angles,
            ring: self.ring,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            work: ground.address(self.work)?,
            taps: ground.address(self.taps)?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            layers: ground.address(self.layers)?,
            sheets: ground.address(self.sheets)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_past)(&raw, queue) }, of.why)
    }
}

/// What Qwen4's drafter keeps of up to sixteen rows, in one launch on one card: for each of its five layers both heads of keys and values
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPastOne {
    /// 1..=16
    pub rows: i32,
    /// 1..=64. chats that the card has room for
    pub slots: i32,
    /// 0..=63. the slot of each row's chat
    pub which: [i32; 16],
    /// 0..=15. which of its chat's rows it is
    pub nth: [i32; 16],
    /// 16..=1073741824. bytes from a slot's sheet to the next one's
    pub stride: i32,
    /// 0..=1073741820. where in a sheet stands the place of the chat's first row, i32
    pub first: i32,
    /// 0..=1073741820. the cosines and sines of its rows, f32 [rows][2][64]
    pub angles: i32,
    /// 0..=1073741820. keys and values, as qwen_block_one reads them
    pub ring: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post: Spot,
    /// read and written: u8 [41216], at a multiple of 16
    pub work: Spot,
    /// read: half [rows][5][2048], at a multiple of 16
    pub taps: Spot,
    /// read: half [2048][10240], at a multiple of 16. whole fc
    pub matrix: Spot,
    /// read: half [2048], at a multiple of 16
    pub norm: Spot,
    /// read: u8 [493042176], at a multiple of 16. five whole one-card layers and final norm
    pub layers: Spot,
    /// read and written: u8 [slots][stride], at a multiple of 16
    pub sheets: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPastOne {
    rows: i32,
    slots: i32,
    which: [i32; 16],
    nth: [i32; 16],
    stride: i32,
    first: i32,
    angles: i32,
    ring: i32,
    state: u64,
    post: u64,
    work: u64,
    taps: u64,
    matrix: u64,
    norm: u64,
    layers: u64,
    sheets: u64,
}
const _: () = assert!(size_of::<RawQwenPastOne>() == 216 && std::mem::offset_of!(RawQwenPastOne, sheets) == 208);

impl QwenPastOne {
    pub const NAME: &'static str = "draft_qwen_past_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(41216)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(10240)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `layers` has; none if the numbers make no size.
    pub fn layers_bytes() -> Option<u64> {
        bytes(8, &[whole(493042176)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("nth", &self.nth, 0..=15)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        range("first", &[self.first], 0..=1073741820)?;
        range("angles", &[self.angles], 0..=1073741820)?;
        range("ring", &[self.ring], 0..=1073741820)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.layers.takes("layers", Self::layers_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post", self.post.first(Self::post_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "taps", self.taps.first(Self::taps_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "layers", self.layers.first(Self::layers_bytes())),
            (Use::InOut, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPastOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPastOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            nth: self.nth,
            stride: self.stride,
            first: self.first,
            angles: self.angles,
            ring: self.ring,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            work: ground.address(self.work)?,
            taps: ground.address(self.taps)?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            layers: ground.address(self.layers)?,
            sheets: ground.address(self.sheets)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_past_one)(&raw, queue) }, of.why)
    }
}

/// What a ten-tap, four-KV-head Qwen4 drafter keeps of up to sixteen rows on each of four cards
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPastTen {
    /// 0..=3
    pub rank: i32,
    /// 1..=16
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 16],
    /// 0..=15
    pub nth: [i32; 16],
    /// 16..=1073741824
    pub stride: i32,
    /// 0..=1073741820
    pub first: i32,
    /// 0..=1073741820
    pub angles: i32,
    /// 0..=1073741820
    pub ring: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post0: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post1: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post2: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post3: Spot,
    /// read and written: u8 [20736], at a multiple of 16
    pub work: Spot,
    /// read: half [rows][10][2048], at a multiple of 16
    pub taps: Spot,
    /// read: half [512][20480], at a multiple of 16
    pub matrix: Spot,
    /// read: half [2048], at a multiple of 16
    pub norm: Spot,
    /// read: u8 [157497856], at a multiple of 16
    pub layers: Spot,
    /// read and written: u8 [slots][stride], at a multiple of 16
    pub sheets: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPastTen {
    rank: i32,
    rows: i32,
    slots: i32,
    which: [i32; 16],
    nth: [i32; 16],
    stride: i32,
    first: i32,
    angles: i32,
    ring: i32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    work: u64,
    taps: u64,
    matrix: u64,
    norm: u64,
    layers: u64,
    sheets: u64,
}
const _: () = assert!(size_of::<RawQwenPastTen>() == 248 && std::mem::offset_of!(RawQwenPastTen, sheets) == 240);

impl QwenPastTen {
    pub const NAME: &'static str = "draft_qwen_past_ten";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post0` has; none if the numbers make no size.
    pub fn post0_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `post1` has; none if the numbers make no size.
    pub fn post1_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `post2` has; none if the numbers make no size.
    pub fn post2_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `post3` has; none if the numbers make no size.
    pub fn post3_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(20736)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(10), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(20480)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `layers` has; none if the numbers make no size.
    pub fn layers_bytes() -> Option<u64> {
        bytes(8, &[whole(157497856)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("nth", &self.nth, 0..=15)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        range("first", &[self.first], 0..=1073741820)?;
        range("angles", &[self.angles], 0..=1073741820)?;
        range("ring", &[self.ring], 0..=1073741820)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.layers.takes("layers", Self::layers_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post0", self.post0.first(Self::post0_bytes())),
            (Use::InOut, "post1", self.post1.first(Self::post1_bytes())),
            (Use::InOut, "post2", self.post2.first(Self::post2_bytes())),
            (Use::InOut, "post3", self.post3.first(Self::post3_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "taps", self.taps.first(Self::taps_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "layers", self.layers.first(Self::layers_bytes())),
            (Use::InOut, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPastTen> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPastTen {
            rank: self.rank,
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            nth: self.nth,
            stride: self.stride,
            first: self.first,
            angles: self.angles,
            ring: self.ring,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            work: ground.address(self.work)?,
            taps: ground.address(self.taps)?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            layers: ground.address(self.layers)?,
            sheets: ground.address(self.sheets)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_past_ten)(&raw, queue) }, of.why)
    }
}

/// What a ten-tap, four-KV-head Qwen4 drafter keeps of up to sixteen rows on one card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPastTenOne {
    /// 1..=16
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 16],
    /// 0..=15
    pub nth: [i32; 16],
    /// 16..=1073741824
    pub stride: i32,
    /// 0..=1073741820
    pub first: i32,
    /// 0..=1073741820
    pub angles: i32,
    /// 0..=1073741820
    pub ring: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [196608], at a multiple of 16
    pub post: Spot,
    /// read and written: u8 [82176], at a multiple of 16
    pub work: Spot,
    /// read: half [rows][10][2048], at a multiple of 16
    pub taps: Spot,
    /// read: half [2048][20480], at a multiple of 16
    pub matrix: Spot,
    /// read: half [2048], at a multiple of 16
    pub norm: Spot,
    /// read: u8 [503527936], at a multiple of 16
    pub layers: Spot,
    /// read and written: u8 [slots][stride], at a multiple of 16
    pub sheets: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPastTenOne {
    rows: i32,
    slots: i32,
    which: [i32; 16],
    nth: [i32; 16],
    stride: i32,
    first: i32,
    angles: i32,
    ring: i32,
    state: u64,
    post: u64,
    work: u64,
    taps: u64,
    matrix: u64,
    norm: u64,
    layers: u64,
    sheets: u64,
}
const _: () = assert!(size_of::<RawQwenPastTenOne>() == 216 && std::mem::offset_of!(RawQwenPastTenOne, sheets) == 208);

impl QwenPastTenOne {
    pub const NAME: &'static str = "draft_qwen_past_ten_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(196608)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(82176)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(10), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(20480)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `layers` has; none if the numbers make no size.
    pub fn layers_bytes() -> Option<u64> {
        bytes(8, &[whole(503527936)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("nth", &self.nth, 0..=15)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        range("first", &[self.first], 0..=1073741820)?;
        range("angles", &[self.angles], 0..=1073741820)?;
        range("ring", &[self.ring], 0..=1073741820)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.layers.takes("layers", Self::layers_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post", self.post.first(Self::post_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "taps", self.taps.first(Self::taps_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "layers", self.layers.first(Self::layers_bytes())),
            (Use::InOut, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPastTenOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPastTenOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            nth: self.nth,
            stride: self.stride,
            first: self.first,
            angles: self.angles,
            ring: self.ring,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            work: ground.address(self.work)?,
            taps: ground.address(self.taps)?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            layers: ground.address(self.layers)?,
            sheets: ground.address(self.sheets)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_past_ten_one)(&raw, queue) }, of.why)
    }
}

/// All five layers of Qwen4's drafter in one launch on each of four cards, for up to sixteen rows: of every chat its last word and a mask for each guess. What the cards tell each other, and what the blocks of a card do, is in it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenBlock {
    /// 0..=3
    pub rank: i32,
    /// 2..=16. chats times block
    pub rows: i32,
    /// 2..=8. rows of a chat
    pub block: i32,
    /// 1..=64. chats that the card has room for
    pub slots: i32,
    /// 0..=63. each chat's slot
    pub which: [i32; 8],
    /// 0..=1. whether its last round had guesses: then its word and how many of them were right stand in its sheet, else its word begins its answer
    pub guessed: [i32; 8],
    /// 16..=1048576. bytes from a slot's answer to the next one's, a multiple of 4
    pub answered: i32,
    /// 16..=1073741824. bytes from a slot's sheet to the next one's; this and the next five are multiples of 4
    pub stride: i32,
    /// 0..=1073741820. where in a sheet stands how many words lay before the last round's guesses, i32
    pub root: i32,
    /// 0..=1073741820. how many of those were right, i32
    pub extra: i32,
    /// 0..=1073741820. and the word behind them, i32
    pub anchor: i32,
    /// 0..=1073741820. cosines and sines of the fifteen places from `root` on, f32 [15][2][64]
    pub turns: i32,
    /// 0..=1073741820. keys and values of the last 2,048 words, a word at its place modulo 2,056, half [5][2][2056][2][128]
    pub ring: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [2621440], at a multiple of 16
    pub post0: Spot,
    /// read and written: u8 [2621440], at a multiple of 16
    pub post1: Spot,
    /// read and written: u8 [2621440], at a multiple of 16
    pub post2: Spot,
    /// read and written: u8 [2621440], at a multiple of 16
    pub post3: Spot,
    /// read and written: u8 [6103808], at a multiple of 16
    pub work: Spot,
    /// read: half [248320][2048], at a multiple of 16
    pub embed: Spot,
    /// read: u8 [147012096], at a multiple of 16. as the pack has them, but the output and the down matrix have all rows and this card's columns (crates/qwen4/src/draft_block.rs)
    pub layers: Spot,
    /// read: u8 [slots][stride], at a multiple of 16
    pub sheets: Spot,
    /// read: u8 [slots][answered], at a multiple of 4
    pub answers: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenBlock {
    rank: i32,
    rows: i32,
    block: i32,
    slots: i32,
    which: [i32; 8],
    guessed: [i32; 8],
    answered: i32,
    stride: i32,
    root: i32,
    extra: i32,
    anchor: i32,
    turns: i32,
    ring: i32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    work: u64,
    embed: u64,
    layers: u64,
    sheets: u64,
    answers: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenBlock>() == 200 && std::mem::offset_of!(RawQwenBlock, output) == 192);

impl QwenBlock {
    pub const NAME: &'static str = "draft_qwen_block";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post0` has; none if the numbers make no size.
    pub fn post0_bytes() -> Option<u64> {
        bytes(8, &[whole(2621440)])
    }

    /// So many bytes `post1` has; none if the numbers make no size.
    pub fn post1_bytes() -> Option<u64> {
        bytes(8, &[whole(2621440)])
    }

    /// So many bytes `post2` has; none if the numbers make no size.
    pub fn post2_bytes() -> Option<u64> {
        bytes(8, &[whole(2621440)])
    }

    /// So many bytes `post3` has; none if the numbers make no size.
    pub fn post3_bytes() -> Option<u64> {
        bytes(8, &[whole(2621440)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(6103808)])
    }

    /// So many bytes `embed` has; none if the numbers make no size.
    pub fn embed_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(2048)])
    }

    /// So many bytes `layers` has; none if the numbers make no size.
    pub fn layers_bytes() -> Option<u64> {
        bytes(8, &[whole(147012096)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `answers` has; none if the numbers make no size.
    pub fn answers_bytes(slots: i32, answered: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(answered)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 2..=16)?;
        range("block", &[self.block], 2..=8)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("guessed", &self.guessed, 0..=1)?;
        range("answered", &[self.answered], 16..=1048576)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        range("root", &[self.root], 0..=1073741820)?;
        range("extra", &[self.extra], 0..=1073741820)?;
        range("anchor", &[self.anchor], 0..=1073741820)?;
        range("turns", &[self.turns], 0..=1073741820)?;
        range("ring", &[self.ring], 0..=1073741820)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.embed.takes("embed", Self::embed_bytes(), 16)?;
        self.layers.takes("layers", Self::layers_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 16)?;
        self.answers.takes("answers", Self::answers_bytes(self.slots, self.answered), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post0", self.post0.first(Self::post0_bytes())),
            (Use::InOut, "post1", self.post1.first(Self::post1_bytes())),
            (Use::InOut, "post2", self.post2.first(Self::post2_bytes())),
            (Use::InOut, "post3", self.post3.first(Self::post3_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "embed", self.embed.first(Self::embed_bytes())),
            (Use::In, "layers", self.layers.first(Self::layers_bytes())),
            (Use::In, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
            (Use::In, "answers", self.answers.first(Self::answers_bytes(self.slots, self.answered))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenBlock> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenBlock {
            rank: self.rank,
            rows: self.rows,
            block: self.block,
            slots: self.slots,
            which: self.which,
            guessed: self.guessed,
            answered: self.answered,
            stride: self.stride,
            root: self.root,
            extra: self.extra,
            anchor: self.anchor,
            turns: self.turns,
            ring: self.ring,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            work: ground.address(self.work)?,
            embed: ground.address(self.embed)?,
            layers: ground.address(self.layers)?,
            sheets: ground.address(self.sheets)?,
            answers: ground.address(self.answers)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_block)(&raw, queue) }, of.why)
    }
}

/// All five layers of Qwen4's drafter in one launch on one card, for up to sixteen rows: of every chat its last word and a mask for each guess
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenBlockOne {
    /// 2..=16. chats times block
    pub rows: i32,
    /// 2..=8. rows of a chat
    pub block: i32,
    /// 1..=64. chats that the card has room for
    pub slots: i32,
    /// 0..=63. each chat's slot
    pub which: [i32; 8],
    /// 0..=1. whether its last round had guesses
    pub guessed: [i32; 8],
    /// 16..=1048576. bytes from a slot's answer to the next one's, a multiple of 4
    pub answered: i32,
    /// 16..=1073741824. bytes from a slot's sheet to the next one's; this and the next five are multiples of 4
    pub stride: i32,
    /// 0..=1073741820. where in a sheet stands how many words lay before the last round's guesses, i32
    pub root: i32,
    /// 0..=1073741820. how many of those were right, i32
    pub extra: i32,
    /// 0..=1073741820. and the word behind them, i32
    pub anchor: i32,
    /// 0..=1073741820. cosines and sines of the fifteen places from `root` on, f32 [15][2][64]
    pub turns: i32,
    /// 0..=1073741820. keys and values of the last 2,048 words, half [5][2][2056][2][128]
    pub ring: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [15132928], at a multiple of 16
    pub work: Spot,
    /// read: half [248320][2048], at a multiple of 16
    pub embed: Spot,
    /// read: u8 [493042176], at a multiple of 16. five whole one-card layers with L4_16 overlays in gate/up and final norm
    pub layers: Spot,
    /// read: u8 [slots][stride], at a multiple of 16
    pub sheets: Spot,
    /// read: u8 [slots][answered], at a multiple of 4
    pub answers: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenBlockOne {
    rows: i32,
    block: i32,
    slots: i32,
    which: [i32; 8],
    guessed: [i32; 8],
    answered: i32,
    stride: i32,
    root: i32,
    extra: i32,
    anchor: i32,
    turns: i32,
    ring: i32,
    state: u64,
    work: u64,
    embed: u64,
    layers: u64,
    sheets: u64,
    answers: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenBlockOne>() == 160 && std::mem::offset_of!(RawQwenBlockOne, output) == 152);

impl QwenBlockOne {
    pub const NAME: &'static str = "draft_qwen_block_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(15132928)])
    }

    /// So many bytes `embed` has; none if the numbers make no size.
    pub fn embed_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(2048)])
    }

    /// So many bytes `layers` has; none if the numbers make no size.
    pub fn layers_bytes() -> Option<u64> {
        bytes(8, &[whole(493042176)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `answers` has; none if the numbers make no size.
    pub fn answers_bytes(slots: i32, answered: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(answered)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=16)?;
        range("block", &[self.block], 2..=8)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("guessed", &self.guessed, 0..=1)?;
        range("answered", &[self.answered], 16..=1048576)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        range("root", &[self.root], 0..=1073741820)?;
        range("extra", &[self.extra], 0..=1073741820)?;
        range("anchor", &[self.anchor], 0..=1073741820)?;
        range("turns", &[self.turns], 0..=1073741820)?;
        range("ring", &[self.ring], 0..=1073741820)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.embed.takes("embed", Self::embed_bytes(), 16)?;
        self.layers.takes("layers", Self::layers_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 16)?;
        self.answers.takes("answers", Self::answers_bytes(self.slots, self.answered), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "embed", self.embed.first(Self::embed_bytes())),
            (Use::In, "layers", self.layers.first(Self::layers_bytes())),
            (Use::In, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
            (Use::In, "answers", self.answers.first(Self::answers_bytes(self.slots, self.answered))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenBlockOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenBlockOne {
            rows: self.rows,
            block: self.block,
            slots: self.slots,
            which: self.which,
            guessed: self.guessed,
            answered: self.answered,
            stride: self.stride,
            root: self.root,
            extra: self.extra,
            anchor: self.anchor,
            turns: self.turns,
            ring: self.ring,
            state: ground.address(self.state)?,
            work: ground.address(self.work)?,
            embed: ground.address(self.embed)?,
            layers: ground.address(self.layers)?,
            sheets: ground.address(self.sheets)?,
            answers: ground.address(self.answers)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_block_one)(&raw, queue) }, of.why)
    }
}

/// All five layers of a four-KV-head Qwen4 drafter in one launch on each of four cards
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenBlockFour {
    /// 0..=3
    pub rank: i32,
    /// 2..=16
    pub rows: i32,
    /// 2..=8
    pub block: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=1
    pub guessed: [i32; 8],
    /// 16..=1048576
    pub answered: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// 0..=1073741820
    pub root: i32,
    /// 0..=1073741820
    pub extra: i32,
    /// 0..=1073741820
    pub anchor: i32,
    /// 0..=1073741820
    pub turns: i32,
    /// 0..=1073741820
    pub ring: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [2621440], at a multiple of 16
    pub post0: Spot,
    /// read and written: u8 [2621440], at a multiple of 16
    pub post1: Spot,
    /// read and written: u8 [2621440], at a multiple of 16
    pub post2: Spot,
    /// read and written: u8 [2621440], at a multiple of 16
    pub post3: Spot,
    /// read and written: u8 [6103808], at a multiple of 16
    pub work: Spot,
    /// read: half [248320][2048], at a multiple of 16
    pub embed: Spot,
    /// read: u8 [157497856], at a multiple of 16
    pub layers: Spot,
    /// read: u8 [slots][stride], at a multiple of 16
    pub sheets: Spot,
    /// read: u8 [slots][answered], at a multiple of 4
    pub answers: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenBlockFour {
    rank: i32,
    rows: i32,
    block: i32,
    slots: i32,
    which: [i32; 8],
    guessed: [i32; 8],
    answered: i32,
    stride: i32,
    root: i32,
    extra: i32,
    anchor: i32,
    turns: i32,
    ring: i32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    work: u64,
    embed: u64,
    layers: u64,
    sheets: u64,
    answers: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenBlockFour>() == 200 && std::mem::offset_of!(RawQwenBlockFour, output) == 192);

impl QwenBlockFour {
    pub const NAME: &'static str = "draft_qwen_block_four";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post0` has; none if the numbers make no size.
    pub fn post0_bytes() -> Option<u64> {
        bytes(8, &[whole(2621440)])
    }

    /// So many bytes `post1` has; none if the numbers make no size.
    pub fn post1_bytes() -> Option<u64> {
        bytes(8, &[whole(2621440)])
    }

    /// So many bytes `post2` has; none if the numbers make no size.
    pub fn post2_bytes() -> Option<u64> {
        bytes(8, &[whole(2621440)])
    }

    /// So many bytes `post3` has; none if the numbers make no size.
    pub fn post3_bytes() -> Option<u64> {
        bytes(8, &[whole(2621440)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(6103808)])
    }

    /// So many bytes `embed` has; none if the numbers make no size.
    pub fn embed_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(2048)])
    }

    /// So many bytes `layers` has; none if the numbers make no size.
    pub fn layers_bytes() -> Option<u64> {
        bytes(8, &[whole(157497856)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `answers` has; none if the numbers make no size.
    pub fn answers_bytes(slots: i32, answered: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(answered)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 2..=16)?;
        range("block", &[self.block], 2..=8)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("guessed", &self.guessed, 0..=1)?;
        range("answered", &[self.answered], 16..=1048576)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        range("root", &[self.root], 0..=1073741820)?;
        range("extra", &[self.extra], 0..=1073741820)?;
        range("anchor", &[self.anchor], 0..=1073741820)?;
        range("turns", &[self.turns], 0..=1073741820)?;
        range("ring", &[self.ring], 0..=1073741820)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.embed.takes("embed", Self::embed_bytes(), 16)?;
        self.layers.takes("layers", Self::layers_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 16)?;
        self.answers.takes("answers", Self::answers_bytes(self.slots, self.answered), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post0", self.post0.first(Self::post0_bytes())),
            (Use::InOut, "post1", self.post1.first(Self::post1_bytes())),
            (Use::InOut, "post2", self.post2.first(Self::post2_bytes())),
            (Use::InOut, "post3", self.post3.first(Self::post3_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "embed", self.embed.first(Self::embed_bytes())),
            (Use::In, "layers", self.layers.first(Self::layers_bytes())),
            (Use::In, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
            (Use::In, "answers", self.answers.first(Self::answers_bytes(self.slots, self.answered))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenBlockFour> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenBlockFour {
            rank: self.rank,
            rows: self.rows,
            block: self.block,
            slots: self.slots,
            which: self.which,
            guessed: self.guessed,
            answered: self.answered,
            stride: self.stride,
            root: self.root,
            extra: self.extra,
            anchor: self.anchor,
            turns: self.turns,
            ring: self.ring,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            work: ground.address(self.work)?,
            embed: ground.address(self.embed)?,
            layers: ground.address(self.layers)?,
            sheets: ground.address(self.sheets)?,
            answers: ground.address(self.answers)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_block_four)(&raw, queue) }, of.why)
    }
}

/// All five layers of a four-KV-head Qwen4 drafter in one launch on one card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenBlockFourOne {
    /// 2..=16
    pub rows: i32,
    /// 2..=8
    pub block: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=1
    pub guessed: [i32; 8],
    /// 16..=1048576
    pub answered: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// 0..=1073741820
    pub root: i32,
    /// 0..=1073741820
    pub extra: i32,
    /// 0..=1073741820
    pub anchor: i32,
    /// 0..=1073741820
    pub turns: i32,
    /// 0..=1073741820
    pub ring: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [15296768], at a multiple of 16
    pub work: Spot,
    /// read: half [248320][2048], at a multiple of 16
    pub embed: Spot,
    /// read: u8 [503527936], at a multiple of 16
    pub layers: Spot,
    /// read: u8 [slots][stride], at a multiple of 16
    pub sheets: Spot,
    /// read: u8 [slots][answered], at a multiple of 4
    pub answers: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenBlockFourOne {
    rows: i32,
    block: i32,
    slots: i32,
    which: [i32; 8],
    guessed: [i32; 8],
    answered: i32,
    stride: i32,
    root: i32,
    extra: i32,
    anchor: i32,
    turns: i32,
    ring: i32,
    state: u64,
    work: u64,
    embed: u64,
    layers: u64,
    sheets: u64,
    answers: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenBlockFourOne>() == 160 && std::mem::offset_of!(RawQwenBlockFourOne, output) == 152);

impl QwenBlockFourOne {
    pub const NAME: &'static str = "draft_qwen_block_four_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(15296768)])
    }

    /// So many bytes `embed` has; none if the numbers make no size.
    pub fn embed_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(2048)])
    }

    /// So many bytes `layers` has; none if the numbers make no size.
    pub fn layers_bytes() -> Option<u64> {
        bytes(8, &[whole(503527936)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `answers` has; none if the numbers make no size.
    pub fn answers_bytes(slots: i32, answered: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(answered)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=16)?;
        range("block", &[self.block], 2..=8)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("guessed", &self.guessed, 0..=1)?;
        range("answered", &[self.answered], 16..=1048576)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        range("root", &[self.root], 0..=1073741820)?;
        range("extra", &[self.extra], 0..=1073741820)?;
        range("anchor", &[self.anchor], 0..=1073741820)?;
        range("turns", &[self.turns], 0..=1073741820)?;
        range("ring", &[self.ring], 0..=1073741820)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.embed.takes("embed", Self::embed_bytes(), 16)?;
        self.layers.takes("layers", Self::layers_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 16)?;
        self.answers.takes("answers", Self::answers_bytes(self.slots, self.answered), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "embed", self.embed.first(Self::embed_bytes())),
            (Use::In, "layers", self.layers.first(Self::layers_bytes())),
            (Use::In, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
            (Use::In, "answers", self.answers.first(Self::answers_bytes(self.slots, self.answered))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenBlockFourOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenBlockFourOne {
            rows: self.rows,
            block: self.block,
            slots: self.slots,
            which: self.which,
            guessed: self.guessed,
            answered: self.answered,
            stride: self.stride,
            root: self.root,
            extra: self.extra,
            anchor: self.anchor,
            turns: self.turns,
            ring: self.ring,
            state: ground.address(self.state)?,
            work: ground.address(self.work)?,
            embed: ground.address(self.embed)?,
            layers: ground.address(self.layers)?,
            sheets: ground.address(self.sheets)?,
            answers: ground.address(self.answers)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_block_four_one)(&raw, queue) }, of.why)
    }
}

/// Qwen4 turns and causal attention over independent K,V rings
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenRings {
    /// 2..=4
    pub chats: i32,
    /// 2..=8
    pub rows: i32,
    /// read: i32 [1], at a multiple of 4
    pub first0: Spot,
    /// read: i32 [1], at a multiple of 4; may be missing
    pub extra0: Option<Spot>,
    /// read: f32 [rows + 7][128], at a multiple of 16
    pub angles0: Spot,
    /// read: half [2][2056][256], at a multiple of 16
    pub ring0: Spot,
    /// read: i32 [1], at a multiple of 4
    pub first1: Spot,
    /// read: i32 [1], at a multiple of 4; may be missing
    pub extra1: Option<Spot>,
    /// read: f32 [rows + 7][128], at a multiple of 16
    pub angles1: Spot,
    /// read: half [2][2056][256], at a multiple of 16
    pub ring1: Spot,
    /// read: i32 [1], at a multiple of 4; may be missing
    pub first2: Option<Spot>,
    /// read: i32 [1], at a multiple of 4; may be missing
    pub extra2: Option<Spot>,
    /// read: f32 [rows + 7][128], at a multiple of 16; may be missing
    pub angles2: Option<Spot>,
    /// read: half [2][2056][256], at a multiple of 16; may be missing
    pub ring2: Option<Spot>,
    /// read: i32 [1], at a multiple of 4; may be missing
    pub first3: Option<Spot>,
    /// read: i32 [1], at a multiple of 4; may be missing
    pub extra3: Option<Spot>,
    /// read: f32 [rows + 7][128], at a multiple of 16; may be missing
    pub angles3: Option<Spot>,
    /// read: half [2][2056][256], at a multiple of 16; may be missing
    pub ring3: Option<Spot>,
    /// read: half [128], at a multiple of 16
    pub q_norm: Spot,
    /// read: half [128], at a multiple of 16
    pub k_norm: Spot,
    /// read and written: half [chats * rows][2048], at a multiple of 16
    pub q: Spot,
    /// read and written: half [chats * rows][256], at a multiple of 16
    pub k: Spot,
    /// read: half [chats * rows][256], at a multiple of 16
    pub v: Spot,
    /// work space: f32 [chats * rows][16][32][130], at a multiple of 4
    pub sums: Spot,
    /// written: half [chats * rows][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenRings {
    chats: i32,
    rows: i32,
    first0: u64,
    extra0: u64,
    angles0: u64,
    ring0: u64,
    first1: u64,
    extra1: u64,
    angles1: u64,
    ring1: u64,
    first2: u64,
    extra2: u64,
    angles2: u64,
    ring2: u64,
    first3: u64,
    extra3: u64,
    angles3: u64,
    ring3: u64,
    q_norm: u64,
    k_norm: u64,
    q: u64,
    k: u64,
    v: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenRings>() == 192 && std::mem::offset_of!(RawQwenRings, output) == 184);

impl QwenRings {
    pub const NAME: &'static str = "draft_qwen_rings";

    /// So many bytes `first0` has; none if the numbers make no size.
    pub fn first0_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `extra0` has; none if the numbers make no size.
    pub fn extra0_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `angles0` has; none if the numbers make no size.
    pub fn angles0_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(7)), whole(128)])
    }

    /// So many bytes `ring0` has; none if the numbers make no size.
    pub fn ring0_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(2056), whole(256)])
    }

    /// So many bytes `first1` has; none if the numbers make no size.
    pub fn first1_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `extra1` has; none if the numbers make no size.
    pub fn extra1_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `angles1` has; none if the numbers make no size.
    pub fn angles1_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(7)), whole(128)])
    }

    /// So many bytes `ring1` has; none if the numbers make no size.
    pub fn ring1_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(2056), whole(256)])
    }

    /// So many bytes `first2` has; none if the numbers make no size.
    pub fn first2_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `extra2` has; none if the numbers make no size.
    pub fn extra2_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `angles2` has; none if the numbers make no size.
    pub fn angles2_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(7)), whole(128)])
    }

    /// So many bytes `ring2` has; none if the numbers make no size.
    pub fn ring2_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(2056), whole(256)])
    }

    /// So many bytes `first3` has; none if the numbers make no size.
    pub fn first3_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `extra3` has; none if the numbers make no size.
    pub fn extra3_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `angles3` has; none if the numbers make no size.
    pub fn angles3_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(7)), whole(128)])
    }

    /// So many bytes `ring3` has; none if the numbers make no size.
    pub fn ring3_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(2056), whole(256)])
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
    pub fn q_bytes(chats: i32, rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(rows)), whole(2048)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(chats: i32, rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(rows)), whole(256)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(chats: i32, rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(rows)), whole(256)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(chats: i32, rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(rows)), whole(16), whole(32), whole(130)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(chats: i32, rows: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(rows)), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 2..=4)?;
        range("rows", &[self.rows], 2..=8)?;
        self.first0.takes("first0", Self::first0_bytes(), 4)?;
        self.extra0.map_or(Ok(()), |spot| spot.takes("extra0", Self::extra0_bytes(), 4))?;
        self.angles0.takes("angles0", Self::angles0_bytes(self.rows), 16)?;
        self.ring0.takes("ring0", Self::ring0_bytes(), 16)?;
        self.first1.takes("first1", Self::first1_bytes(), 4)?;
        self.extra1.map_or(Ok(()), |spot| spot.takes("extra1", Self::extra1_bytes(), 4))?;
        self.angles1.takes("angles1", Self::angles1_bytes(self.rows), 16)?;
        self.ring1.takes("ring1", Self::ring1_bytes(), 16)?;
        self.first2.map_or(Ok(()), |spot| spot.takes("first2", Self::first2_bytes(), 4))?;
        self.extra2.map_or(Ok(()), |spot| spot.takes("extra2", Self::extra2_bytes(), 4))?;
        self.angles2.map_or(Ok(()), |spot| spot.takes("angles2", Self::angles2_bytes(self.rows), 16))?;
        self.ring2.map_or(Ok(()), |spot| spot.takes("ring2", Self::ring2_bytes(), 16))?;
        self.first3.map_or(Ok(()), |spot| spot.takes("first3", Self::first3_bytes(), 4))?;
        self.extra3.map_or(Ok(()), |spot| spot.takes("extra3", Self::extra3_bytes(), 4))?;
        self.angles3.map_or(Ok(()), |spot| spot.takes("angles3", Self::angles3_bytes(self.rows), 16))?;
        self.ring3.map_or(Ok(()), |spot| spot.takes("ring3", Self::ring3_bytes(), 16))?;
        self.q_norm.takes("q_norm", Self::q_norm_bytes(), 16)?;
        self.k_norm.takes("k_norm", Self::k_norm_bytes(), 16)?;
        self.q.takes("q", Self::q_bytes(self.chats, self.rows), 16)?;
        self.k.takes("k", Self::k_bytes(self.chats, self.rows), 16)?;
        self.v.takes("v", Self::v_bytes(self.chats, self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.chats, self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.chats, self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "first0", self.first0.first(Self::first0_bytes()))),
            self.extra0.map(|spot| (Use::In, "extra0", spot.first(Self::extra0_bytes()))),
            Some((Use::In, "angles0", self.angles0.first(Self::angles0_bytes(self.rows)))),
            Some((Use::In, "ring0", self.ring0.first(Self::ring0_bytes()))),
            Some((Use::In, "first1", self.first1.first(Self::first1_bytes()))),
            self.extra1.map(|spot| (Use::In, "extra1", spot.first(Self::extra1_bytes()))),
            Some((Use::In, "angles1", self.angles1.first(Self::angles1_bytes(self.rows)))),
            Some((Use::In, "ring1", self.ring1.first(Self::ring1_bytes()))),
            self.first2.map(|spot| (Use::In, "first2", spot.first(Self::first2_bytes()))),
            self.extra2.map(|spot| (Use::In, "extra2", spot.first(Self::extra2_bytes()))),
            self.angles2.map(|spot| (Use::In, "angles2", spot.first(Self::angles2_bytes(self.rows)))),
            self.ring2.map(|spot| (Use::In, "ring2", spot.first(Self::ring2_bytes()))),
            self.first3.map(|spot| (Use::In, "first3", spot.first(Self::first3_bytes()))),
            self.extra3.map(|spot| (Use::In, "extra3", spot.first(Self::extra3_bytes()))),
            self.angles3.map(|spot| (Use::In, "angles3", spot.first(Self::angles3_bytes(self.rows)))),
            self.ring3.map(|spot| (Use::In, "ring3", spot.first(Self::ring3_bytes()))),
            Some((Use::In, "q_norm", self.q_norm.first(Self::q_norm_bytes()))),
            Some((Use::In, "k_norm", self.k_norm.first(Self::k_norm_bytes()))),
            Some((Use::InOut, "q", self.q.first(Self::q_bytes(self.chats, self.rows)))),
            Some((Use::InOut, "k", self.k.first(Self::k_bytes(self.chats, self.rows)))),
            Some((Use::In, "v", self.v.first(Self::v_bytes(self.chats, self.rows)))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.chats, self.rows)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.chats, self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenRings> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenRings {
            chats: self.chats,
            rows: self.rows,
            first0: ground.address(self.first0)?,
            extra0: self.extra0.map_or(Ok(0), |spot| ground.address(spot))?,
            angles0: ground.address(self.angles0)?,
            ring0: ground.address(self.ring0)?,
            first1: ground.address(self.first1)?,
            extra1: self.extra1.map_or(Ok(0), |spot| ground.address(spot))?,
            angles1: ground.address(self.angles1)?,
            ring1: ground.address(self.ring1)?,
            first2: self.first2.map_or(Ok(0), |spot| ground.address(spot))?,
            extra2: self.extra2.map_or(Ok(0), |spot| ground.address(spot))?,
            angles2: self.angles2.map_or(Ok(0), |spot| ground.address(spot))?,
            ring2: self.ring2.map_or(Ok(0), |spot| ground.address(spot))?,
            first3: self.first3.map_or(Ok(0), |spot| ground.address(spot))?,
            extra3: self.extra3.map_or(Ok(0), |spot| ground.address(spot))?,
            angles3: self.angles3.map_or(Ok(0), |spot| ground.address(spot))?,
            ring3: self.ring3.map_or(Ok(0), |spot| ground.address(spot))?,
            q_norm: ground.address(self.q_norm)?,
            k_norm: ground.address(self.k_norm)?,
            q: ground.address(self.q)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_rings)(&raw, queue) }, of.why)
    }
}

/// Take one highest-scoring successor at each position, with the selected codebook rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chain {
    /// 1..=7
    pub steps: i32,
    /// read: i32 [1], at a multiple of 4
    pub anchor: Spot,
    /// read: i32 [steps][16], at a multiple of 4
    pub ids: Spot,
    /// read: f32 [steps][16], at a multiple of 4
    pub scores: Spot,
    /// read: half [steps][256], at a multiple of 16
    pub projected: Spot,
    /// 16..=248320
    pub entries: i32,
    /// read: half [256], at a multiple of 16; may be missing
    pub roots: Option<Spot>,
    /// read: half [entries][256], at a multiple of 16
    pub before: Spot,
    /// read: half [entries][256], at a multiple of 16
    pub after: Spot,
    /// written: i32 [2 + (2 * steps)], at a multiple of 4
    pub answer: Spot,
}

#[repr(C)]
pub(crate) struct RawChain {
    steps: i32,
    anchor: u64,
    ids: u64,
    scores: u64,
    projected: u64,
    entries: i32,
    roots: u64,
    before: u64,
    after: u64,
    answer: u64,
}
const _: () = assert!(size_of::<RawChain>() == 80 && std::mem::offset_of!(RawChain, answer) == 72);

impl Chain {
    pub const NAME: &'static str = "draft_chain";

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(steps: i32) -> Option<u64> {
        bytes(32, &[whole(steps), whole(16)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(steps: i32) -> Option<u64> {
        bytes(32, &[whole(steps), whole(16)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(steps: i32) -> Option<u64> {
        bytes(16, &[whole(steps), whole(256)])
    }

    /// So many bytes `roots` has; none if the numbers make no size.
    pub fn roots_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(entries: i32) -> Option<u64> {
        bytes(16, &[whole(entries), whole(256)])
    }

    /// So many bytes `after` has; none if the numbers make no size.
    pub fn after_bytes(entries: i32) -> Option<u64> {
        bytes(16, &[whole(entries), whole(256)])
    }

    /// So many bytes `answer` has; none if the numbers make no size.
    pub fn answer_bytes(steps: i32) -> Option<u64> {
        bytes(32, &[plus(whole(2), times(whole(2), whole(steps)))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 1..=7)?;
        self.anchor.takes("anchor", Self::anchor_bytes(), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.steps), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.steps), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.steps), 16)?;
        range("entries", &[self.entries], 16..=248320)?;
        self.roots.map_or(Ok(()), |spot| spot.takes("roots", Self::roots_bytes(), 16))?;
        self.before.takes("before", Self::before_bytes(self.entries), 16)?;
        self.after.takes("after", Self::after_bytes(self.entries), 16)?;
        self.answer.takes("answer", Self::answer_bytes(self.steps), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "anchor", self.anchor.first(Self::anchor_bytes()))),
            Some((Use::In, "ids", self.ids.first(Self::ids_bytes(self.steps)))),
            Some((Use::In, "scores", self.scores.first(Self::scores_bytes(self.steps)))),
            Some((Use::In, "projected", self.projected.first(Self::projected_bytes(self.steps)))),
            self.roots.map(|spot| (Use::In, "roots", spot.first(Self::roots_bytes()))),
            Some((Use::In, "before", self.before.first(Self::before_bytes(self.entries)))),
            Some((Use::In, "after", self.after.first(Self::after_bytes(self.entries)))),
            Some((Use::Out, "answer", self.answer.first(Self::answer_bytes(self.steps)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawChain> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawChain {
            steps: self.steps,
            anchor: ground.address(self.anchor)?,
            ids: ground.address(self.ids)?,
            scores: ground.address(self.scores)?,
            projected: ground.address(self.projected)?,
            entries: self.entries,
            roots: self.roots.map_or(Ok(0), |spot| ground.address(spot))?,
            before: ground.address(self.before)?,
            after: ground.address(self.after)?,
            answer: ground.address(self.answer)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.chain)(&raw, queue) }, of.why)
    }
}

/// Positions, unscaled turns and cleared ring table or the counters of spark_context
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkStamp {
    /// 1..=4092
    pub rows: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub following: Option<Spot>,
    /// written: i32 [1], at a multiple of 4
    pub kept: Spot,
    /// written: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// written: f32 [rows][64], at a multiple of 4
    pub angles: Spot,
    /// written: i32 [4162], at a multiple of 4
    pub clear: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkStamp {
    rows: i32,
    meta: u64,
    following: u64,
    kept: u64,
    positions: u64,
    angles: u64,
    clear: u64,
}
const _: () = assert!(size_of::<RawSparkStamp>() == 56 && std::mem::offset_of!(RawSparkStamp, clear) == 48);

impl SparkStamp {
    pub const NAME: &'static str = "draft_spark_stamp";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `following` has; none if the numbers make no size.
    pub fn following_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `clear` has; none if the numbers make no size.
    pub fn clear_bytes() -> Option<u64> {
        bytes(32, &[whole(4162)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.following.map_or(Ok(()), |spot| spot.takes("following", Self::following_bytes(), 4))?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.clear.takes("clear", Self::clear_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            self.following.map(|spot| (Use::In, "following", spot.first(Self::following_bytes()))),
            Some((Use::Out, "kept", self.kept.first(Self::kept_bytes()))),
            Some((Use::Out, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::Out, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::Out, "clear", self.clear.first(Self::clear_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkStamp> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkStamp {
            rows: self.rows,
            meta: ground.address(self.meta)?,
            following: self.following.map_or(Ok(0), |spot| ground.address(spot))?,
            kept: ground.address(self.kept)?,
            positions: ground.address(self.positions)?,
            angles: ground.address(self.angles)?,
            clear: ground.address(self.clear)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_stamp)(&raw, queue) }, of.why)
    }
}

/// Publish the longest verified prefix and seed the next draft
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkConfirm {
    /// 1..=6
    pub rows: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: i32 [1], at a multiple of 4
    pub kept: Spot,
    /// read: u64 [rows], at a multiple of 8
    pub tokens: Spot,
    /// written: i32 [14], at a multiple of 4
    pub report: Spot,
    /// written: i32 [8], at a multiple of 4
    pub following: Spot,
    /// written: i32 [5], at a multiple of 4
    pub noise: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkConfirm {
    rows: i32,
    meta: u64,
    kept: u64,
    tokens: u64,
    report: u64,
    following: u64,
    noise: u64,
}
const _: () = assert!(size_of::<RawSparkConfirm>() == 56 && std::mem::offset_of!(RawSparkConfirm, noise) == 48);

impl SparkConfirm {
    pub const NAME: &'static str = "draft_spark_confirm";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `report` has; none if the numbers make no size.
    pub fn report_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `following` has; none if the numbers make no size.
    pub fn following_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `noise` has; none if the numbers make no size.
    pub fn noise_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
        self.tokens.takes("tokens", Self::tokens_bytes(self.rows), 8)?;
        self.report.takes("report", Self::report_bytes(), 4)?;
        self.following.takes("following", Self::following_bytes(), 4)?;
        self.noise.takes("noise", Self::noise_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "kept", self.kept.first(Self::kept_bytes())),
            (Use::In, "tokens", self.tokens.first(Self::tokens_bytes(self.rows))),
            (Use::Out, "report", self.report.first(Self::report_bytes())),
            (Use::Out, "following", self.following.first(Self::following_bytes())),
            (Use::Out, "noise", self.noise.first(Self::noise_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkConfirm> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkConfirm {
            rows: self.rows,
            meta: ground.address(self.meta)?,
            kept: ground.address(self.kept)?,
            tokens: ground.address(self.tokens)?,
            report: ground.address(self.report)?,
            following: ground.address(self.following)?,
            noise: ground.address(self.noise)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_confirm)(&raw, queue) }, of.why)
    }
}

/// Join two verified causal slices (6 + tail) into one prefix, two 56-byte receipts, and one next draft anchor
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkConfirmWide {
    /// 7..=8
    pub rows: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// read: i32 [1], at a multiple of 4
    pub kept0: Spot,
    /// read: u64 [6], at a multiple of 8
    pub tokens0: Spot,
    /// read: i32 [1], at a multiple of 4
    pub kept1: Spot,
    /// read: u64 [rows - 6], at a multiple of 8
    pub tokens1: Spot,
    /// written: i32 [2][14], at a multiple of 4
    pub report: Spot,
    /// written: i32 [8], at a multiple of 4
    pub following: Spot,
    /// written: i32 [5], at a multiple of 4
    pub noise: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkConfirmWide {
    rows: i32,
    meta: u64,
    drafts: u64,
    kept0: u64,
    tokens0: u64,
    kept1: u64,
    tokens1: u64,
    report: u64,
    following: u64,
    noise: u64,
}
const _: () = assert!(size_of::<RawSparkConfirmWide>() == 80 && std::mem::offset_of!(RawSparkConfirmWide, noise) == 72);

impl SparkConfirmWide {
    pub const NAME: &'static str = "draft_spark_confirm_wide";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `kept0` has; none if the numbers make no size.
    pub fn kept0_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `tokens0` has; none if the numbers make no size.
    pub fn tokens0_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `kept1` has; none if the numbers make no size.
    pub fn kept1_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `tokens1` has; none if the numbers make no size.
    pub fn tokens1_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[less(whole(rows), whole(6))])
    }

    /// So many bytes `report` has; none if the numbers make no size.
    pub fn report_bytes() -> Option<u64> {
        bytes(32, &[whole(2), whole(14)])
    }

    /// So many bytes `following` has; none if the numbers make no size.
    pub fn following_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `noise` has; none if the numbers make no size.
    pub fn noise_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=8)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.kept0.takes("kept0", Self::kept0_bytes(), 4)?;
        self.tokens0.takes("tokens0", Self::tokens0_bytes(), 8)?;
        self.kept1.takes("kept1", Self::kept1_bytes(), 4)?;
        self.tokens1.takes("tokens1", Self::tokens1_bytes(self.rows), 8)?;
        self.report.takes("report", Self::report_bytes(), 4)?;
        self.following.takes("following", Self::following_bytes(), 4)?;
        self.noise.takes("noise", Self::noise_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows))),
            (Use::In, "kept0", self.kept0.first(Self::kept0_bytes())),
            (Use::In, "tokens0", self.tokens0.first(Self::tokens0_bytes())),
            (Use::In, "kept1", self.kept1.first(Self::kept1_bytes())),
            (Use::In, "tokens1", self.tokens1.first(Self::tokens1_bytes(self.rows))),
            (Use::Out, "report", self.report.first(Self::report_bytes())),
            (Use::Out, "following", self.following.first(Self::following_bytes())),
            (Use::Out, "noise", self.noise.first(Self::noise_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkConfirmWide> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkConfirmWide {
            rows: self.rows,
            meta: ground.address(self.meta)?,
            drafts: ground.address(self.drafts)?,
            kept0: ground.address(self.kept0)?,
            tokens0: ground.address(self.tokens0)?,
            kept1: ground.address(self.kept1)?,
            tokens1: ground.address(self.tokens1)?,
            report: ground.address(self.report)?,
            following: ground.address(self.following)?,
            noise: ground.address(self.noise)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_confirm_wide)(&raw, queue) }, of.why)
    }
}

/// Collapse four residual streams, unless spark_settle has, and lay out what the draw needs
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkFlat {
    /// 1..=6
    pub rows: i32,
    /// read: f32 [rows][4][5120], at a multiple of 4; may be missing
    pub wide: Option<Spot>,
    /// read: f32 [rows][4], at a multiple of 4; may be missing
    pub pre: Option<Spot>,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: i32 [4], at a multiple of 4. the chat's key as two halves, the bits of the temperature (zero greedy) and of a row's part of a full round (below zero: keep all guesses)
    pub dice: Spot,
    /// read: i32 [5], at a multiple of 4; may be missing
    pub anchor: Option<Spot>,
    /// written: f32 [rows][5120], at a multiple of 4; may be missing. with wide and pre or without both
    pub hidden: Option<Spot>,
    /// written: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// written: f32 [10], at a multiple of 4. initialize both halves before the proposal head
    pub trust: Spot,
    /// written: i32 [16], at a multiple of 4. anchor64,key64,temp,cost,floor[5],arrived,flag[2],padding
    pub control: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkFlat {
    rows: i32,
    wide: u64,
    pre: u64,
    meta: u64,
    dice: u64,
    anchor: u64,
    hidden: u64,
    positions: u64,
    trust: u64,
    control: u64,
}
const _: () = assert!(size_of::<RawSparkFlat>() == 80 && std::mem::offset_of!(RawSparkFlat, control) == 72);

impl SparkFlat {
    pub const NAME: &'static str = "draft_spark_flat";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `dice` has; none if the numbers make no size.
    pub fn dice_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(5120)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `trust` has; none if the numbers make no size.
    pub fn trust_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `control` has; none if the numbers make no size.
    pub fn control_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.wide.map_or(Ok(()), |spot| spot.takes("wide", Self::wide_bytes(self.rows), 4))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.rows), 4))?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.dice.takes("dice", Self::dice_bytes(), 4)?;
        self.anchor.map_or(Ok(()), |spot| spot.takes("anchor", Self::anchor_bytes(), 4))?;
        self.hidden.map_or(Ok(()), |spot| spot.takes("hidden", Self::hidden_bytes(self.rows), 4))?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.trust.takes("trust", Self::trust_bytes(), 4)?;
        self.control.takes("control", Self::control_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.wide.map(|spot| (Use::In, "wide", spot.first(Self::wide_bytes(self.rows)))),
            self.pre.map(|spot| (Use::In, "pre", spot.first(Self::pre_bytes(self.rows)))),
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::In, "dice", self.dice.first(Self::dice_bytes()))),
            self.anchor.map(|spot| (Use::In, "anchor", spot.first(Self::anchor_bytes()))),
            self.hidden.map(|spot| (Use::Out, "hidden", spot.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Out, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::Out, "trust", self.trust.first(Self::trust_bytes()))),
            Some((Use::Out, "control", self.control.first(Self::control_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkFlat> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkFlat {
            rows: self.rows,
            wide: self.wide.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            meta: ground.address(self.meta)?,
            dice: ground.address(self.dice)?,
            anchor: self.anchor.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: self.hidden.map_or(Ok(0), |spot| ground.address(spot))?,
            positions: ground.address(self.positions)?,
            trust: ground.address(self.trust)?,
            control: ground.address(self.control)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_flat)(&raw, queue) }, of.why)
    }
}

/// Finish the desk receipt with the proposals that are worth a row and confidence. Behind them -1, or -2 where the confidence is no number
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkNote {
    /// read: u64 [5], at a multiple of 8
    pub tokens: Spot,
    /// read: f32 [10], at a multiple of 4
    pub trust: Spot,
    /// read and written: i32 [14], at a multiple of 4
    pub report: Spot,
    /// written: f32 [5], at a multiple of 4
    pub confidence: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkNote {
    tokens: u64,
    trust: u64,
    report: u64,
    confidence: u64,
}
const _: () = assert!(size_of::<RawSparkNote>() == 32 && std::mem::offset_of!(RawSparkNote, confidence) == 24);

impl SparkNote {
    pub const NAME: &'static str = "draft_spark_note";

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `trust` has; none if the numbers make no size.
    pub fn trust_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `report` has; none if the numbers make no size.
    pub fn report_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `confidence` has; none if the numbers make no size.
    pub fn confidence_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.tokens.takes("tokens", Self::tokens_bytes(), 8)?;
        self.trust.takes("trust", Self::trust_bytes(), 4)?;
        self.report.takes("report", Self::report_bytes(), 4)?;
        self.confidence.takes("confidence", Self::confidence_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "tokens", self.tokens.first(Self::tokens_bytes())),
            (Use::In, "trust", self.trust.first(Self::trust_bytes())),
            (Use::InOut, "report", self.report.first(Self::report_bytes())),
            (Use::Out, "confidence", self.confidence.first(Self::confidence_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkNote> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkNote {
            tokens: ground.address(self.tokens)?,
            trust: ground.address(self.trust)?,
            report: ground.address(self.report)?,
            confidence: ground.address(self.confidence)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_note)(&raw, queue) }, of.why)
    }
}

/// Input-major half vocabulary, full or a rank quarter, one through six rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkLogits {
    /// 1..=6
    pub rows: i32,
    /// 32320..=129280
    pub columns: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub input: Spot,
    /// read: half [5120][columns], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkLogits {
    rows: i32,
    columns: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSparkLogits>() == 32 && std::mem::offset_of!(RawSparkLogits, output) == 24);

impl SparkLogits {
    pub const NAME: &'static str = "draft_spark_logits";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(5120), whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("columns", &[self.columns], 32320..=129280)?;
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkLogits> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkLogits {
            rows: self.rows,
            columns: self.columns,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_logits)(&raw, queue) }, of.why)
    }
}

/// A quarter of the head made ready for spark_scan and spark_sift: the panel, how far it can miss, and the full numbers word by word
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkPanel {
    /// read and written: half [5120][32320], at a multiple of 16. before: input by input. After: word by word, [32320][5120], each as few.cuh's `chained` says
    pub matrix: Spot,
    /// read and written: half [32320][5120], at a multiple of 16. zero after
    pub room: Spot,
    /// written: u8 [1010][80][1344], at a multiple of 16
    pub panel: Spot,
    /// written: f32 [32320], at a multiple of 16. times the length of a row: the most by which spark_scan's score differs from the full head's
    pub miss: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkPanel {
    matrix: u64,
    room: u64,
    panel: u64,
    miss: u64,
}
const _: () = assert!(size_of::<RawSparkPanel>() == 32 && std::mem::offset_of!(RawSparkPanel, miss) == 24);

impl SparkPanel {
    pub const NAME: &'static str = "draft_spark_panel";

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(5120), whole(32320)])
    }

    /// So many bytes `room` has; none if the numbers make no size.
    pub fn room_bytes() -> Option<u64> {
        bytes(16, &[whole(32320), whole(5120)])
    }

    /// So many bytes `panel` has; none if the numbers make no size.
    pub fn panel_bytes() -> Option<u64> {
        bytes(8, &[whole(1010), whole(80), whole(1344)])
    }

    /// So many bytes `miss` has; none if the numbers make no size.
    pub fn miss_bytes() -> Option<u64> {
        bytes(32, &[whole(32320)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.room.takes("room", Self::room_bytes(), 16)?;
        self.panel.takes("panel", Self::panel_bytes(), 16)?;
        self.miss.takes("miss", Self::miss_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::InOut, "room", self.room.first(Self::room_bytes())),
            (Use::Out, "panel", self.panel.first(Self::panel_bytes())),
            (Use::Out, "miss", self.miss.first(Self::miss_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkPanel> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkPanel {
            matrix: ground.address(self.matrix)?,
            room: ground.address(self.room)?,
            panel: ground.address(self.panel)?,
            miss: ground.address(self.miss)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_panel)(&raw, queue) }, of.why)
    }
}

/// The scores of a quarter's words in five bits
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkScan {
    /// 1..=8
    pub rows: i32,
    /// -1..=32319. a word that neither the target nor its drafter may say: less than every score. -1: none
    pub barred: i32,
    /// read: half [640][8][8], at a multiple of 16. woven, from spark_head
    pub input: Spot,
    /// read: u8 [1010][80][1344], at a multiple of 16
    pub panel: Spot,
    /// written: half [rows][32320], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkScan {
    rows: i32,
    barred: i32,
    input: u64,
    panel: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSparkScan>() == 32 && std::mem::offset_of!(RawSparkScan, output) == 24);

impl SparkScan {
    pub const NAME: &'static str = "draft_spark_scan";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes() -> Option<u64> {
        bytes(16, &[whole(640), whole(8), whole(8)])
    }

    /// So many bytes `panel` has; none if the numbers make no size.
    pub fn panel_bytes() -> Option<u64> {
        bytes(8, &[whole(1010), whole(80), whole(1344)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32320)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("barred", &[self.barred], -1..=32319)?;
        self.input.takes("input", Self::input_bytes(), 16)?;
        self.panel.takes("panel", Self::panel_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes())),
            (Use::In, "panel", self.panel.first(Self::panel_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkScan> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkScan {
            rows: self.rows,
            barred: self.barred,
            input: ground.address(self.input)?,
            panel: ground.address(self.panel)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_scan)(&raw, queue) }, of.why)
    }
}

/// The words of a round's rows over four cards, from few-bit scores and the full scores of those words that can still win
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkSift {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 1..=6
    pub rows: i32,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail3: Spot,
    /// read: half [640][8][8], at a multiple of 16
    pub input: Spot,
    /// read: half [rows][32320], at a multiple of 16
    pub rough: Spot,
    /// read: half [32320][5120], at a multiple of 16. as spark_panel leaves them
    pub words: Spot,
    /// read: f32 [32320], at a multiple of 16
    pub miss: Spot,
    /// read: f32 [1], at a multiple of 4. zero greedy, positive sampled
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// read and written: u32 [5], at a multiple of 4. zero before
    pub counts: Spot,
    /// work space: u8 [838800], at a multiple of 16
    pub room: Spot,
    /// written: u64 [rows], at a multiple of 8. all bits set after kept
    pub tokens: Spot,
    /// written: i32 [1], at a multiple of 4
    pub kept: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkSift {
    status: u64,
    rank: i32,
    rows: i32,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    input: u64,
    rough: u64,
    words: u64,
    miss: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    drafts: u64,
    counts: u64,
    room: u64,
    tokens: u64,
    kept: u64,
}
const _: () = assert!(size_of::<RawSparkSift>() == 144 && std::mem::offset_of!(RawSparkSift, kept) == 136);

impl SparkSift {
    pub const NAME: &'static str = "draft_spark_sift";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes() -> Option<u64> {
        bytes(16, &[whole(640), whole(8), whole(8)])
    }

    /// So many bytes `rough` has; none if the numbers make no size.
    pub fn rough_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32320)])
    }

    /// So many bytes `words` has; none if the numbers make no size.
    pub fn words_bytes() -> Option<u64> {
        bytes(16, &[whole(32320), whole(5120)])
    }

    /// So many bytes `miss` has; none if the numbers make no size.
    pub fn miss_bytes() -> Option<u64> {
        bytes(32, &[whole(32320)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `room` has; none if the numbers make no size.
    pub fn room_bytes() -> Option<u64> {
        bytes(8, &[whole(838800)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=6)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(), 16)?;
        self.rough.takes("rough", Self::rough_bytes(self.rows), 16)?;
        self.words.takes("words", Self::words_bytes(), 16)?;
        self.miss.takes("miss", Self::miss_bytes(), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.room.takes("room", Self::room_bytes(), 16)?;
        self.tokens.takes("tokens", Self::tokens_bytes(self.rows), 8)?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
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
            (Use::In, "input", self.input.first(Self::input_bytes())),
            (Use::In, "rough", self.rough.first(Self::rough_bytes(self.rows))),
            (Use::In, "words", self.words.first(Self::words_bytes())),
            (Use::In, "miss", self.miss.first(Self::miss_bytes())),
            (Use::In, "temperature", self.temperature.first(Self::temperature_bytes())),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
            (Use::Work, "room", self.room.first(Self::room_bytes())),
            (Use::Out, "tokens", self.tokens.first(Self::tokens_bytes(self.rows))),
            (Use::Out, "kept", self.kept.first(Self::kept_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkSift> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkSift {
            status: ground.address(self.status)?,
            rank: self.rank,
            rows: self.rows,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            input: ground.address(self.input)?,
            rough: ground.address(self.rough)?,
            words: ground.address(self.words)?,
            miss: ground.address(self.miss)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            drafts: ground.address(self.drafts)?,
            counts: ground.address(self.counts)?,
            room: ground.address(self.room)?,
            tokens: ground.address(self.tokens)?,
            kept: ground.address(self.kept)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_sift)(&raw, queue) }, of.why)
    }
}

/// Collapse residual streams if given, prepare draw control/positions, and run final RMS + optional confidence
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkFlatHead {
    /// 1..=6
    pub rows: i32,
    /// read: f32 [rows][4][5120], at a multiple of 4; may be missing
    pub wide: Option<Spot>,
    /// read: f32 [rows][4], at a multiple of 4; may be missing
    pub pre: Option<Spot>,
    /// read: f32 [rows][5120], at a multiple of 4; may be missing
    pub input: Option<Spot>,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: i32 [4], at a multiple of 4
    pub dice: Spot,
    /// read: i32 [5], at a multiple of 4; may be missing
    pub anchor: Option<Spot>,
    /// read: f32 [5120], at a multiple of 4
    pub norm: Spot,
    /// read: f32 [5120], at a multiple of 4; may be missing
    pub projection: Option<Spot>,
    /// written: half [rows][5120], at a multiple of 16; may be missing
    pub output: Option<Spot>,
    /// written: half [640][8][8], at a multiple of 16; may be missing
    pub woven: Option<Spot>,
    /// written: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// written: f32 [10], at a multiple of 4
    pub trust: Spot,
    /// written: i32 [16], at a multiple of 4
    pub control: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkFlatHead {
    rows: i32,
    wide: u64,
    pre: u64,
    input: u64,
    meta: u64,
    dice: u64,
    anchor: u64,
    norm: u64,
    projection: u64,
    output: u64,
    woven: u64,
    positions: u64,
    trust: u64,
    control: u64,
}
const _: () = assert!(size_of::<RawSparkFlatHead>() == 112 && std::mem::offset_of!(RawSparkFlatHead, control) == 104);

impl SparkFlatHead {
    pub const NAME: &'static str = "draft_spark_flat_head";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(5120)])
    }

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `dice` has; none if the numbers make no size.
    pub fn dice_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(5120)])
    }

    /// So many bytes `projection` has; none if the numbers make no size.
    pub fn projection_bytes() -> Option<u64> {
        bytes(32, &[whole(5120)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `woven` has; none if the numbers make no size.
    pub fn woven_bytes() -> Option<u64> {
        bytes(16, &[whole(640), whole(8), whole(8)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `trust` has; none if the numbers make no size.
    pub fn trust_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `control` has; none if the numbers make no size.
    pub fn control_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.wide.map_or(Ok(()), |spot| spot.takes("wide", Self::wide_bytes(self.rows), 4))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.rows), 4))?;
        self.input.map_or(Ok(()), |spot| spot.takes("input", Self::input_bytes(self.rows), 4))?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.dice.takes("dice", Self::dice_bytes(), 4)?;
        self.anchor.map_or(Ok(()), |spot| spot.takes("anchor", Self::anchor_bytes(), 4))?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.projection.map_or(Ok(()), |spot| spot.takes("projection", Self::projection_bytes(), 4))?;
        self.output.map_or(Ok(()), |spot| spot.takes("output", Self::output_bytes(self.rows), 16))?;
        self.woven.map_or(Ok(()), |spot| spot.takes("woven", Self::woven_bytes(), 16))?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.trust.takes("trust", Self::trust_bytes(), 4)?;
        self.control.takes("control", Self::control_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.wide.map(|spot| (Use::In, "wide", spot.first(Self::wide_bytes(self.rows)))),
            self.pre.map(|spot| (Use::In, "pre", spot.first(Self::pre_bytes(self.rows)))),
            self.input.map(|spot| (Use::In, "input", spot.first(Self::input_bytes(self.rows)))),
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::In, "dice", self.dice.first(Self::dice_bytes()))),
            self.anchor.map(|spot| (Use::In, "anchor", spot.first(Self::anchor_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            self.projection.map(|spot| (Use::In, "projection", spot.first(Self::projection_bytes()))),
            self.output.map(|spot| (Use::Out, "output", spot.first(Self::output_bytes(self.rows)))),
            self.woven.map(|spot| (Use::Out, "woven", spot.first(Self::woven_bytes()))),
            Some((Use::Out, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::Out, "trust", self.trust.first(Self::trust_bytes()))),
            Some((Use::Out, "control", self.control.first(Self::control_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkFlatHead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkFlatHead {
            rows: self.rows,
            wide: self.wide.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            input: self.input.map_or(Ok(0), |spot| ground.address(spot))?,
            meta: ground.address(self.meta)?,
            dice: ground.address(self.dice)?,
            anchor: self.anchor.map_or(Ok(0), |spot| ground.address(spot))?,
            norm: ground.address(self.norm)?,
            projection: self.projection.map_or(Ok(0), |spot| ground.address(spot))?,
            output: self.output.map_or(Ok(0), |spot| ground.address(spot))?,
            woven: self.woven.map_or(Ok(0), |spot| ground.address(spot))?,
            positions: ground.address(self.positions)?,
            trust: ground.address(self.trust)?,
            control: ground.address(self.control)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_flat_head)(&raw, queue) }, of.why)
    }
}

/// Multi-chat spark_flat (2..=4 chats) fused with shared 8-row spark_head into woven
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkFlatHeadMulti {
    /// 2..=8
    pub rows: i32,
    /// 2..=4
    pub chats: i32,
    /// 1..=6
    pub rows0: i32,
    /// 1..=6
    pub rows1: i32,
    /// 0..=6
    pub rows2: i32,
    /// 0..=6
    pub rows3: i32,
    /// read: f32 [rows][4][5120], at a multiple of 16
    pub wide: Spot,
    /// read: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// read: f32 [5120], at a multiple of 16
    pub norm: Spot,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4
    pub meta1: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// read: i32 [4], at a multiple of 4
    pub dice0: Spot,
    /// read: i32 [4], at a multiple of 4
    pub dice1: Spot,
    /// read: i32 [4], at a multiple of 4; may be missing
    pub dice2: Option<Spot>,
    /// read: i32 [4], at a multiple of 4; may be missing
    pub dice3: Option<Spot>,
    /// written: half [640][8][8], at a multiple of 16
    pub woven: Spot,
    /// written: u64 [rows0], at a multiple of 8
    pub positions0: Spot,
    /// written: u64 [rows1], at a multiple of 8
    pub positions1: Spot,
    /// written: u64 [rows2], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// written: u64 [rows3], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// written: f32 [10], at a multiple of 16
    pub trust0: Spot,
    /// written: f32 [10], at a multiple of 16
    pub trust1: Spot,
    /// written: f32 [10], at a multiple of 16; may be missing
    pub trust2: Option<Spot>,
    /// written: f32 [10], at a multiple of 16; may be missing
    pub trust3: Option<Spot>,
    /// written: i32 [16], at a multiple of 16
    pub control0: Spot,
    /// written: i32 [16], at a multiple of 16
    pub control1: Spot,
    /// written: i32 [16], at a multiple of 16; may be missing
    pub control2: Option<Spot>,
    /// written: i32 [16], at a multiple of 16; may be missing
    pub control3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkFlatHeadMulti {
    rows: i32,
    chats: i32,
    rows0: i32,
    rows1: i32,
    rows2: i32,
    rows3: i32,
    wide: u64,
    pre: u64,
    norm: u64,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    dice0: u64,
    dice1: u64,
    dice2: u64,
    dice3: u64,
    woven: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    trust0: u64,
    trust1: u64,
    trust2: u64,
    trust3: u64,
    control0: u64,
    control1: u64,
    control2: u64,
    control3: u64,
}
const _: () = assert!(size_of::<RawSparkFlatHeadMulti>() == 216 && std::mem::offset_of!(RawSparkFlatHeadMulti, control3) == 208);

impl SparkFlatHeadMulti {
    pub const NAME: &'static str = "draft_spark_flat_head_multi";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(5120)])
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

    /// So many bytes `dice0` has; none if the numbers make no size.
    pub fn dice0_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `dice1` has; none if the numbers make no size.
    pub fn dice1_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `dice2` has; none if the numbers make no size.
    pub fn dice2_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `dice3` has; none if the numbers make no size.
    pub fn dice3_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `woven` has; none if the numbers make no size.
    pub fn woven_bytes() -> Option<u64> {
        bytes(16, &[whole(640), whole(8), whole(8)])
    }

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes(rows0: i32) -> Option<u64> {
        bytes(64, &[whole(rows0)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes(rows1: i32) -> Option<u64> {
        bytes(64, &[whole(rows1)])
    }

    /// So many bytes `positions2` has; none if the numbers make no size.
    pub fn positions2_bytes(rows2: i32) -> Option<u64> {
        bytes(64, &[whole(rows2)])
    }

    /// So many bytes `positions3` has; none if the numbers make no size.
    pub fn positions3_bytes(rows3: i32) -> Option<u64> {
        bytes(64, &[whole(rows3)])
    }

    /// So many bytes `trust0` has; none if the numbers make no size.
    pub fn trust0_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust1` has; none if the numbers make no size.
    pub fn trust1_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust2` has; none if the numbers make no size.
    pub fn trust2_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust3` has; none if the numbers make no size.
    pub fn trust3_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `control0` has; none if the numbers make no size.
    pub fn control0_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control1` has; none if the numbers make no size.
    pub fn control1_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control2` has; none if the numbers make no size.
    pub fn control2_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control3` has; none if the numbers make no size.
    pub fn control3_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=8)?;
        range("chats", &[self.chats], 2..=4)?;
        range("rows0", &[self.rows0], 1..=6)?;
        range("rows1", &[self.rows1], 1..=6)?;
        range("rows2", &[self.rows2], 0..=6)?;
        range("rows3", &[self.rows3], 0..=6)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.takes("meta1", Self::meta1_bytes(), 4)?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.dice0.takes("dice0", Self::dice0_bytes(), 4)?;
        self.dice1.takes("dice1", Self::dice1_bytes(), 4)?;
        self.dice2.map_or(Ok(()), |spot| spot.takes("dice2", Self::dice2_bytes(), 4))?;
        self.dice3.map_or(Ok(()), |spot| spot.takes("dice3", Self::dice3_bytes(), 4))?;
        self.woven.takes("woven", Self::woven_bytes(), 16)?;
        self.positions0.takes("positions0", Self::positions0_bytes(self.rows0), 8)?;
        self.positions1.takes("positions1", Self::positions1_bytes(self.rows1), 8)?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(self.rows2), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(self.rows3), 8))?;
        self.trust0.takes("trust0", Self::trust0_bytes(), 16)?;
        self.trust1.takes("trust1", Self::trust1_bytes(), 16)?;
        self.trust2.map_or(Ok(()), |spot| spot.takes("trust2", Self::trust2_bytes(), 16))?;
        self.trust3.map_or(Ok(()), |spot| spot.takes("trust3", Self::trust3_bytes(), 16))?;
        self.control0.takes("control0", Self::control0_bytes(), 16)?;
        self.control1.takes("control1", Self::control1_bytes(), 16)?;
        self.control2.map_or(Ok(()), |spot| spot.takes("control2", Self::control2_bytes(), 16))?;
        self.control3.map_or(Ok(()), |spot| spot.takes("control3", Self::control3_bytes(), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "pre", self.pre.first(Self::pre_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            Some((Use::In, "meta1", self.meta1.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::In, "dice0", self.dice0.first(Self::dice0_bytes()))),
            Some((Use::In, "dice1", self.dice1.first(Self::dice1_bytes()))),
            self.dice2.map(|spot| (Use::In, "dice2", spot.first(Self::dice2_bytes()))),
            self.dice3.map(|spot| (Use::In, "dice3", spot.first(Self::dice3_bytes()))),
            Some((Use::Out, "woven", self.woven.first(Self::woven_bytes()))),
            Some((Use::Out, "positions0", self.positions0.first(Self::positions0_bytes(self.rows0)))),
            Some((Use::Out, "positions1", self.positions1.first(Self::positions1_bytes(self.rows1)))),
            self.positions2.map(|spot| (Use::Out, "positions2", spot.first(Self::positions2_bytes(self.rows2)))),
            self.positions3.map(|spot| (Use::Out, "positions3", spot.first(Self::positions3_bytes(self.rows3)))),
            Some((Use::Out, "trust0", self.trust0.first(Self::trust0_bytes()))),
            Some((Use::Out, "trust1", self.trust1.first(Self::trust1_bytes()))),
            self.trust2.map(|spot| (Use::Out, "trust2", spot.first(Self::trust2_bytes()))),
            self.trust3.map(|spot| (Use::Out, "trust3", spot.first(Self::trust3_bytes()))),
            Some((Use::Out, "control0", self.control0.first(Self::control0_bytes()))),
            Some((Use::Out, "control1", self.control1.first(Self::control1_bytes()))),
            self.control2.map(|spot| (Use::Out, "control2", spot.first(Self::control2_bytes()))),
            self.control3.map(|spot| (Use::Out, "control3", spot.first(Self::control3_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkFlatHeadMulti> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkFlatHeadMulti {
            rows: self.rows,
            chats: self.chats,
            rows0: self.rows0,
            rows1: self.rows1,
            rows2: self.rows2,
            rows3: self.rows3,
            wide: ground.address(self.wide)?,
            pre: ground.address(self.pre)?,
            norm: ground.address(self.norm)?,
            meta0: ground.address(self.meta0)?,
            meta1: ground.address(self.meta1)?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            dice0: ground.address(self.dice0)?,
            dice1: ground.address(self.dice1)?,
            dice2: self.dice2.map_or(Ok(0), |spot| ground.address(spot))?,
            dice3: self.dice3.map_or(Ok(0), |spot| ground.address(spot))?,
            woven: ground.address(self.woven)?,
            positions0: ground.address(self.positions0)?,
            positions1: ground.address(self.positions1)?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            trust0: ground.address(self.trust0)?,
            trust1: ground.address(self.trust1)?,
            trust2: self.trust2.map_or(Ok(0), |spot| ground.address(spot))?,
            trust3: self.trust3.map_or(Ok(0), |spot| ground.address(spot))?,
            control0: ground.address(self.control0)?,
            control1: ground.address(self.control1)?,
            control2: self.control2.map_or(Ok(0), |spot| ground.address(spot))?,
            control3: self.control3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_flat_head_multi)(&raw, queue) }, of.why)
    }
}

/// Five-bit vocabulary scan for 1 to 24 woven rows (multi-chat draft rows in one panel pass)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkScanMany {
    /// 1..=24
    pub rows: i32,
    /// -1..=32319
    pub barred: i32,
    /// read: half [up(rows, 8) / 8][640][8][8], at a multiple of 16
    pub input: Spot,
    /// read: u8 [1010][80][1344], at a multiple of 16
    pub panel: Spot,
    /// written: half [rows][32320], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkScanMany {
    rows: i32,
    barred: i32,
    input: u64,
    panel: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSparkScanMany>() == 32 && std::mem::offset_of!(RawSparkScanMany, output) == 24);

impl SparkScanMany {
    pub const NAME: &'static str = "draft_spark_scan_many";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(8)), whole(8)), whole(640), whole(8), whole(8)])
    }

    /// So many bytes `panel` has; none if the numbers make no size.
    pub fn panel_bytes() -> Option<u64> {
        bytes(8, &[whole(1010), whole(80), whole(1344)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32320)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=24)?;
        range("barred", &[self.barred], -1..=32319)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.panel.takes("panel", Self::panel_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "panel", self.panel.first(Self::panel_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkScanMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkScanMany {
            rows: self.rows,
            barred: self.barred,
            input: ground.address(self.input)?,
            panel: ground.address(self.panel)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_scan_many)(&raw, queue) }, of.why)
    }
}

/// Multi-chat draft chain flat+head for 2..=4 chats (5*chats rows) into banded woven
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkChainHeadMulti {
    /// 2..=4
    pub chats: i32,
    /// read: f32 [chats * 5][5120], at a multiple of 16
    pub input: Spot,
    /// read: f32 [5120], at a multiple of 16
    pub norm: Spot,
    /// read: f32 [5120], at a multiple of 16
    pub projection: Spot,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4
    pub meta1: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// read: i32 [4], at a multiple of 4
    pub dice0: Spot,
    /// read: i32 [4], at a multiple of 4
    pub dice1: Spot,
    /// read: i32 [4], at a multiple of 4; may be missing
    pub dice2: Option<Spot>,
    /// read: i32 [4], at a multiple of 4; may be missing
    pub dice3: Option<Spot>,
    /// read: i32 [5], at a multiple of 4
    pub anchor0: Spot,
    /// read: i32 [5], at a multiple of 4
    pub anchor1: Spot,
    /// read: i32 [5], at a multiple of 4; may be missing
    pub anchor2: Option<Spot>,
    /// read: i32 [5], at a multiple of 4; may be missing
    pub anchor3: Option<Spot>,
    /// written: half [up((chats * 5), 8) / 8][640][8][8], at a multiple of 16
    pub woven: Spot,
    /// written: u64 [5], at a multiple of 8
    pub positions0: Spot,
    /// written: u64 [5], at a multiple of 8
    pub positions1: Spot,
    /// written: u64 [5], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// written: u64 [5], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// written: f32 [10], at a multiple of 16
    pub trust0: Spot,
    /// written: f32 [10], at a multiple of 16
    pub trust1: Spot,
    /// written: f32 [10], at a multiple of 16; may be missing
    pub trust2: Option<Spot>,
    /// written: f32 [10], at a multiple of 16; may be missing
    pub trust3: Option<Spot>,
    /// written: i32 [16], at a multiple of 16
    pub control0: Spot,
    /// written: i32 [16], at a multiple of 16
    pub control1: Spot,
    /// written: i32 [16], at a multiple of 16; may be missing
    pub control2: Option<Spot>,
    /// written: i32 [16], at a multiple of 16; may be missing
    pub control3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkChainHeadMulti {
    chats: i32,
    input: u64,
    norm: u64,
    projection: u64,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    dice0: u64,
    dice1: u64,
    dice2: u64,
    dice3: u64,
    anchor0: u64,
    anchor1: u64,
    anchor2: u64,
    anchor3: u64,
    woven: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    trust0: u64,
    trust1: u64,
    trust2: u64,
    trust3: u64,
    control0: u64,
    control1: u64,
    control2: u64,
    control3: u64,
}
const _: () = assert!(size_of::<RawSparkChainHeadMulti>() == 232 && std::mem::offset_of!(RawSparkChainHeadMulti, control3) == 224);

impl SparkChainHeadMulti {
    pub const NAME: &'static str = "draft_spark_chain_head_multi";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(5)), whole(5120)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(5120)])
    }

    /// So many bytes `projection` has; none if the numbers make no size.
    pub fn projection_bytes() -> Option<u64> {
        bytes(32, &[whole(5120)])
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

    /// So many bytes `dice0` has; none if the numbers make no size.
    pub fn dice0_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `dice1` has; none if the numbers make no size.
    pub fn dice1_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `dice2` has; none if the numbers make no size.
    pub fn dice2_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `dice3` has; none if the numbers make no size.
    pub fn dice3_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `anchor0` has; none if the numbers make no size.
    pub fn anchor0_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `anchor1` has; none if the numbers make no size.
    pub fn anchor1_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `anchor2` has; none if the numbers make no size.
    pub fn anchor2_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `anchor3` has; none if the numbers make no size.
    pub fn anchor3_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `woven` has; none if the numbers make no size.
    pub fn woven_bytes(chats: i32) -> Option<u64> {
        bytes(16, &[over(up(times(whole(chats), whole(5)), whole(8)), whole(8)), whole(640), whole(8), whole(8)])
    }

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `positions2` has; none if the numbers make no size.
    pub fn positions2_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `positions3` has; none if the numbers make no size.
    pub fn positions3_bytes() -> Option<u64> {
        bytes(64, &[whole(5)])
    }

    /// So many bytes `trust0` has; none if the numbers make no size.
    pub fn trust0_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust1` has; none if the numbers make no size.
    pub fn trust1_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust2` has; none if the numbers make no size.
    pub fn trust2_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `trust3` has; none if the numbers make no size.
    pub fn trust3_bytes() -> Option<u64> {
        bytes(32, &[whole(10)])
    }

    /// So many bytes `control0` has; none if the numbers make no size.
    pub fn control0_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control1` has; none if the numbers make no size.
    pub fn control1_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control2` has; none if the numbers make no size.
    pub fn control2_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control3` has; none if the numbers make no size.
    pub fn control3_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 2..=4)?;
        self.input.takes("input", Self::input_bytes(self.chats), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.projection.takes("projection", Self::projection_bytes(), 16)?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.takes("meta1", Self::meta1_bytes(), 4)?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.dice0.takes("dice0", Self::dice0_bytes(), 4)?;
        self.dice1.takes("dice1", Self::dice1_bytes(), 4)?;
        self.dice2.map_or(Ok(()), |spot| spot.takes("dice2", Self::dice2_bytes(), 4))?;
        self.dice3.map_or(Ok(()), |spot| spot.takes("dice3", Self::dice3_bytes(), 4))?;
        self.anchor0.takes("anchor0", Self::anchor0_bytes(), 4)?;
        self.anchor1.takes("anchor1", Self::anchor1_bytes(), 4)?;
        self.anchor2.map_or(Ok(()), |spot| spot.takes("anchor2", Self::anchor2_bytes(), 4))?;
        self.anchor3.map_or(Ok(()), |spot| spot.takes("anchor3", Self::anchor3_bytes(), 4))?;
        self.woven.takes("woven", Self::woven_bytes(self.chats), 16)?;
        self.positions0.takes("positions0", Self::positions0_bytes(), 8)?;
        self.positions1.takes("positions1", Self::positions1_bytes(), 8)?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(), 8))?;
        self.trust0.takes("trust0", Self::trust0_bytes(), 16)?;
        self.trust1.takes("trust1", Self::trust1_bytes(), 16)?;
        self.trust2.map_or(Ok(()), |spot| spot.takes("trust2", Self::trust2_bytes(), 16))?;
        self.trust3.map_or(Ok(()), |spot| spot.takes("trust3", Self::trust3_bytes(), 16))?;
        self.control0.takes("control0", Self::control0_bytes(), 16)?;
        self.control1.takes("control1", Self::control1_bytes(), 16)?;
        self.control2.map_or(Ok(()), |spot| spot.takes("control2", Self::control2_bytes(), 16))?;
        self.control3.map_or(Ok(()), |spot| spot.takes("control3", Self::control3_bytes(), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.chats)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "projection", self.projection.first(Self::projection_bytes()))),
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            Some((Use::In, "meta1", self.meta1.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::In, "dice0", self.dice0.first(Self::dice0_bytes()))),
            Some((Use::In, "dice1", self.dice1.first(Self::dice1_bytes()))),
            self.dice2.map(|spot| (Use::In, "dice2", spot.first(Self::dice2_bytes()))),
            self.dice3.map(|spot| (Use::In, "dice3", spot.first(Self::dice3_bytes()))),
            Some((Use::In, "anchor0", self.anchor0.first(Self::anchor0_bytes()))),
            Some((Use::In, "anchor1", self.anchor1.first(Self::anchor1_bytes()))),
            self.anchor2.map(|spot| (Use::In, "anchor2", spot.first(Self::anchor2_bytes()))),
            self.anchor3.map(|spot| (Use::In, "anchor3", spot.first(Self::anchor3_bytes()))),
            Some((Use::Out, "woven", self.woven.first(Self::woven_bytes(self.chats)))),
            Some((Use::Out, "positions0", self.positions0.first(Self::positions0_bytes()))),
            Some((Use::Out, "positions1", self.positions1.first(Self::positions1_bytes()))),
            self.positions2.map(|spot| (Use::Out, "positions2", spot.first(Self::positions2_bytes()))),
            self.positions3.map(|spot| (Use::Out, "positions3", spot.first(Self::positions3_bytes()))),
            Some((Use::Out, "trust0", self.trust0.first(Self::trust0_bytes()))),
            Some((Use::Out, "trust1", self.trust1.first(Self::trust1_bytes()))),
            self.trust2.map(|spot| (Use::Out, "trust2", spot.first(Self::trust2_bytes()))),
            self.trust3.map(|spot| (Use::Out, "trust3", spot.first(Self::trust3_bytes()))),
            Some((Use::Out, "control0", self.control0.first(Self::control0_bytes()))),
            Some((Use::Out, "control1", self.control1.first(Self::control1_bytes()))),
            self.control2.map(|spot| (Use::Out, "control2", spot.first(Self::control2_bytes()))),
            self.control3.map(|spot| (Use::Out, "control3", spot.first(Self::control3_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkChainHeadMulti> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkChainHeadMulti {
            chats: self.chats,
            input: ground.address(self.input)?,
            norm: ground.address(self.norm)?,
            projection: ground.address(self.projection)?,
            meta0: ground.address(self.meta0)?,
            meta1: ground.address(self.meta1)?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            dice0: ground.address(self.dice0)?,
            dice1: ground.address(self.dice1)?,
            dice2: self.dice2.map_or(Ok(0), |spot| ground.address(spot))?,
            dice3: self.dice3.map_or(Ok(0), |spot| ground.address(spot))?,
            anchor0: ground.address(self.anchor0)?,
            anchor1: ground.address(self.anchor1)?,
            anchor2: self.anchor2.map_or(Ok(0), |spot| ground.address(spot))?,
            anchor3: self.anchor3.map_or(Ok(0), |spot| ground.address(spot))?,
            woven: ground.address(self.woven)?,
            positions0: ground.address(self.positions0)?,
            positions1: ground.address(self.positions1)?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            trust0: ground.address(self.trust0)?,
            trust1: ground.address(self.trust1)?,
            trust2: self.trust2.map_or(Ok(0), |spot| ground.address(spot))?,
            trust3: self.trust3.map_or(Ok(0), |spot| ground.address(spot))?,
            control0: ground.address(self.control0)?,
            control1: ground.address(self.control1)?,
            control2: self.control2.map_or(Ok(0), |spot| ground.address(spot))?,
            control3: self.control3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_chain_head_multi)(&raw, queue) }, of.why)
    }
}

/// spark_sift fused with spark_confirm and optional spark_context stamp
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkSiftConfirm {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 1..=6
    pub rows: i32,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail3: Spot,
    /// read: half [640][8][8], at a multiple of 16
    pub input: Spot,
    /// read: half [rows][32320], at a multiple of 16
    pub rough: Spot,
    /// read: half [32320][5120], at a multiple of 16
    pub words: Spot,
    /// read: f32 [32320], at a multiple of 16
    pub miss: Spot,
    /// read: f32 [1], at a multiple of 4
    pub temperature: Spot,
    /// read: u64 [1], at a multiple of 8
    pub key: Spot,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// read and written: u32 [5], at a multiple of 4
    pub counts: Spot,
    /// work space: u8 [838800], at a multiple of 16
    pub room: Spot,
    /// written: u64 [rows], at a multiple of 8
    pub tokens: Spot,
    /// written: i32 [1], at a multiple of 4
    pub kept: Spot,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// written: i32 [14], at a multiple of 4
    pub report: Spot,
    /// written: i32 [8], at a multiple of 4
    pub following: Spot,
    /// written: i32 [5], at a multiple of 4
    pub noise: Spot,
    /// written: i32 [1], at a multiple of 4; may be missing
    pub ctx_kept: Option<Spot>,
    /// written: u64 [rows], at a multiple of 8; may be missing
    pub ctx_positions: Option<Spot>,
    /// written: f32 [rows][64], at a multiple of 4; may be missing
    pub ctx_angles: Option<Spot>,
    /// written: i32 [22][3], at a multiple of 4; may be missing
    pub ctx_arrived: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSparkSiftConfirm {
    status: u64,
    rank: i32,
    rows: i32,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    input: u64,
    rough: u64,
    words: u64,
    miss: u64,
    temperature: u64,
    key: u64,
    positions: u64,
    drafts: u64,
    counts: u64,
    room: u64,
    tokens: u64,
    kept: u64,
    meta: u64,
    report: u64,
    following: u64,
    noise: u64,
    ctx_kept: u64,
    ctx_positions: u64,
    ctx_angles: u64,
    ctx_arrived: u64,
}
const _: () = assert!(size_of::<RawSparkSiftConfirm>() == 208 && std::mem::offset_of!(RawSparkSiftConfirm, ctx_arrived) == 200);

impl SparkSiftConfirm {
    pub const NAME: &'static str = "draft_spark_sift_confirm";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes() -> Option<u64> {
        bytes(16, &[whole(640), whole(8), whole(8)])
    }

    /// So many bytes `rough` has; none if the numbers make no size.
    pub fn rough_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32320)])
    }

    /// So many bytes `words` has; none if the numbers make no size.
    pub fn words_bytes() -> Option<u64> {
        bytes(16, &[whole(32320), whole(5120)])
    }

    /// So many bytes `miss` has; none if the numbers make no size.
    pub fn miss_bytes() -> Option<u64> {
        bytes(32, &[whole(32320)])
    }

    /// So many bytes `temperature` has; none if the numbers make no size.
    pub fn temperature_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `room` has; none if the numbers make no size.
    pub fn room_bytes() -> Option<u64> {
        bytes(8, &[whole(838800)])
    }

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `report` has; none if the numbers make no size.
    pub fn report_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `following` has; none if the numbers make no size.
    pub fn following_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `noise` has; none if the numbers make no size.
    pub fn noise_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `ctx_kept` has; none if the numbers make no size.
    pub fn ctx_kept_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ctx_positions` has; none if the numbers make no size.
    pub fn ctx_positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `ctx_angles` has; none if the numbers make no size.
    pub fn ctx_angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `ctx_arrived` has; none if the numbers make no size.
    pub fn ctx_arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(22), whole(3)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=6)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(), 16)?;
        self.rough.takes("rough", Self::rough_bytes(self.rows), 16)?;
        self.words.takes("words", Self::words_bytes(), 16)?;
        self.miss.takes("miss", Self::miss_bytes(), 16)?;
        self.temperature.takes("temperature", Self::temperature_bytes(), 4)?;
        self.key.takes("key", Self::key_bytes(), 8)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.room.takes("room", Self::room_bytes(), 16)?;
        self.tokens.takes("tokens", Self::tokens_bytes(self.rows), 8)?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.report.takes("report", Self::report_bytes(), 4)?;
        self.following.takes("following", Self::following_bytes(), 4)?;
        self.noise.takes("noise", Self::noise_bytes(), 4)?;
        self.ctx_kept.map_or(Ok(()), |spot| spot.takes("ctx_kept", Self::ctx_kept_bytes(), 4))?;
        self.ctx_positions.map_or(Ok(()), |spot| spot.takes("ctx_positions", Self::ctx_positions_bytes(self.rows), 8))?;
        self.ctx_angles.map_or(Ok(()), |spot| spot.takes("ctx_angles", Self::ctx_angles_bytes(self.rows), 4))?;
        self.ctx_arrived.map_or(Ok(()), |spot| spot.takes("ctx_arrived", Self::ctx_arrived_bytes(), 4))?;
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
            Some((Use::In, "input", self.input.first(Self::input_bytes()))),
            Some((Use::In, "rough", self.rough.first(Self::rough_bytes(self.rows)))),
            Some((Use::In, "words", self.words.first(Self::words_bytes()))),
            Some((Use::In, "miss", self.miss.first(Self::miss_bytes()))),
            Some((Use::In, "temperature", self.temperature.first(Self::temperature_bytes()))),
            Some((Use::In, "key", self.key.first(Self::key_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows)))),
            Some((Use::InOut, "counts", self.counts.first(Self::counts_bytes()))),
            Some((Use::Work, "room", self.room.first(Self::room_bytes()))),
            Some((Use::Out, "tokens", self.tokens.first(Self::tokens_bytes(self.rows)))),
            Some((Use::Out, "kept", self.kept.first(Self::kept_bytes()))),
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::Out, "report", self.report.first(Self::report_bytes()))),
            Some((Use::Out, "following", self.following.first(Self::following_bytes()))),
            Some((Use::Out, "noise", self.noise.first(Self::noise_bytes()))),
            self.ctx_kept.map(|spot| (Use::Out, "ctx_kept", spot.first(Self::ctx_kept_bytes()))),
            self.ctx_positions.map(|spot| (Use::Out, "ctx_positions", spot.first(Self::ctx_positions_bytes(self.rows)))),
            self.ctx_angles.map(|spot| (Use::Out, "ctx_angles", spot.first(Self::ctx_angles_bytes(self.rows)))),
            self.ctx_arrived.map(|spot| (Use::Out, "ctx_arrived", spot.first(Self::ctx_arrived_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkSiftConfirm> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkSiftConfirm {
            status: ground.address(self.status)?,
            rank: self.rank,
            rows: self.rows,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            input: ground.address(self.input)?,
            rough: ground.address(self.rough)?,
            words: ground.address(self.words)?,
            miss: ground.address(self.miss)?,
            temperature: ground.address(self.temperature)?,
            key: ground.address(self.key)?,
            positions: ground.address(self.positions)?,
            drafts: ground.address(self.drafts)?,
            counts: ground.address(self.counts)?,
            room: ground.address(self.room)?,
            tokens: ground.address(self.tokens)?,
            kept: ground.address(self.kept)?,
            meta: ground.address(self.meta)?,
            report: ground.address(self.report)?,
            following: ground.address(self.following)?,
            noise: ground.address(self.noise)?,
            ctx_kept: self.ctx_kept.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_positions: self.ctx_positions.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_angles: self.ctx_angles.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_arrived: self.ctx_arrived.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_sift_confirm)(&raw, queue) }, of.why)
    }
}

/// Multi-chat spark_sift + spark_confirm + context stamp for 2..=4 chats (total rows <= 8) in one cooperative TP4 launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkSiftConfirmMany {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub chats: i32,
    /// 2..=8
    pub rows: i32,
    /// 1..=6
    pub rows0: i32,
    /// 1..=6
    pub rows1: i32,
    /// 0..=6
    pub rows2: i32,
    /// 0..=6
    pub rows3: i32,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [2320], at a multiple of 16
    pub mail3: Spot,
    /// read: half [640][8][8], at a multiple of 16
    pub input: Spot,
    /// read: half [rows][32320], at a multiple of 16
    pub rough: Spot,
    /// read: half [32320][5120], at a multiple of 16
    pub words: Spot,
    /// read: f32 [32320], at a multiple of 16
    pub miss: Spot,
    /// read and written: i32 [16], at a multiple of 16
    pub control0: Spot,
    /// read: i32 [16], at a multiple of 16
    pub control1: Spot,
    /// read: i32 [16], at a multiple of 16; may be missing
    pub control2: Option<Spot>,
    /// read: i32 [16], at a multiple of 16; may be missing
    pub control3: Option<Spot>,
    /// read: u64 [rows0], at a multiple of 8
    pub positions0: Spot,
    /// read: u64 [rows1], at a multiple of 8
    pub positions1: Spot,
    /// read: u64 [rows2], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// read: u64 [rows3], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// read: i32 [rows], at a multiple of 4
    pub drafts: Spot,
    /// work space: u8 [1118400], at a multiple of 16
    pub room: Spot,
    /// written: u64 [rows0], at a multiple of 8
    pub tokens0: Spot,
    /// written: u64 [rows1], at a multiple of 8
    pub tokens1: Spot,
    /// written: u64 [rows2], at a multiple of 8; may be missing
    pub tokens2: Option<Spot>,
    /// written: u64 [rows3], at a multiple of 8; may be missing
    pub tokens3: Option<Spot>,
    /// written: i32 [1], at a multiple of 4
    pub kept0: Spot,
    /// written: i32 [1], at a multiple of 4
    pub kept1: Spot,
    /// written: i32 [1], at a multiple of 4; may be missing
    pub kept2: Option<Spot>,
    /// written: i32 [1], at a multiple of 4; may be missing
    pub kept3: Option<Spot>,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4
    pub meta1: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// written: i32 [14], at a multiple of 4
    pub report0: Spot,
    /// written: i32 [14], at a multiple of 4
    pub report1: Spot,
    /// written: i32 [14], at a multiple of 4; may be missing
    pub report2: Option<Spot>,
    /// written: i32 [14], at a multiple of 4; may be missing
    pub report3: Option<Spot>,
    /// written: i32 [8], at a multiple of 4
    pub following0: Spot,
    /// written: i32 [8], at a multiple of 4
    pub following1: Spot,
    /// written: i32 [8], at a multiple of 4; may be missing
    pub following2: Option<Spot>,
    /// written: i32 [8], at a multiple of 4; may be missing
    pub following3: Option<Spot>,
    /// written: i32 [5], at a multiple of 4
    pub noise0: Spot,
    /// written: i32 [5], at a multiple of 4
    pub noise1: Spot,
    /// written: i32 [5], at a multiple of 4; may be missing
    pub noise2: Option<Spot>,
    /// written: i32 [5], at a multiple of 4; may be missing
    pub noise3: Option<Spot>,
    /// written: i32 [1], at a multiple of 4
    pub ctx_kept0: Spot,
    /// written: i32 [1], at a multiple of 4
    pub ctx_kept1: Spot,
    /// written: i32 [1], at a multiple of 4; may be missing
    pub ctx_kept2: Option<Spot>,
    /// written: i32 [1], at a multiple of 4; may be missing
    pub ctx_kept3: Option<Spot>,
    /// written: u64 [rows0], at a multiple of 8
    pub ctx_positions0: Spot,
    /// written: u64 [rows1], at a multiple of 8
    pub ctx_positions1: Spot,
    /// written: u64 [rows2], at a multiple of 8; may be missing
    pub ctx_positions2: Option<Spot>,
    /// written: u64 [rows3], at a multiple of 8; may be missing
    pub ctx_positions3: Option<Spot>,
    /// written: f32 [rows0][64], at a multiple of 4
    pub ctx_angles0: Spot,
    /// written: f32 [rows1][64], at a multiple of 4
    pub ctx_angles1: Spot,
    /// written: f32 [rows2][64], at a multiple of 4; may be missing
    pub ctx_angles2: Option<Spot>,
    /// written: f32 [rows3][64], at a multiple of 4; may be missing
    pub ctx_angles3: Option<Spot>,
    /// written: i32 [3], at a multiple of 4
    pub ctx_arrived: Spot,
}

#[repr(C)]
pub(crate) struct RawSparkSiftConfirmMany {
    status: u64,
    rank: i32,
    chats: i32,
    rows: i32,
    rows0: i32,
    rows1: i32,
    rows2: i32,
    rows3: i32,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    input: u64,
    rough: u64,
    words: u64,
    miss: u64,
    control0: u64,
    control1: u64,
    control2: u64,
    control3: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    drafts: u64,
    room: u64,
    tokens0: u64,
    tokens1: u64,
    tokens2: u64,
    tokens3: u64,
    kept0: u64,
    kept1: u64,
    kept2: u64,
    kept3: u64,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    report0: u64,
    report1: u64,
    report2: u64,
    report3: u64,
    following0: u64,
    following1: u64,
    following2: u64,
    following3: u64,
    noise0: u64,
    noise1: u64,
    noise2: u64,
    noise3: u64,
    ctx_kept0: u64,
    ctx_kept1: u64,
    ctx_kept2: u64,
    ctx_kept3: u64,
    ctx_positions0: u64,
    ctx_positions1: u64,
    ctx_positions2: u64,
    ctx_positions3: u64,
    ctx_angles0: u64,
    ctx_angles1: u64,
    ctx_angles2: u64,
    ctx_angles3: u64,
    ctx_arrived: u64,
}
const _: () = assert!(size_of::<RawSparkSiftConfirmMany>() == 480 && std::mem::offset_of!(RawSparkSiftConfirmMany, ctx_arrived) == 472);

impl SparkSiftConfirmMany {
    pub const NAME: &'static str = "draft_spark_sift_confirm_many";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(2320)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes() -> Option<u64> {
        bytes(16, &[whole(640), whole(8), whole(8)])
    }

    /// So many bytes `rough` has; none if the numbers make no size.
    pub fn rough_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32320)])
    }

    /// So many bytes `words` has; none if the numbers make no size.
    pub fn words_bytes() -> Option<u64> {
        bytes(16, &[whole(32320), whole(5120)])
    }

    /// So many bytes `miss` has; none if the numbers make no size.
    pub fn miss_bytes() -> Option<u64> {
        bytes(32, &[whole(32320)])
    }

    /// So many bytes `control0` has; none if the numbers make no size.
    pub fn control0_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control1` has; none if the numbers make no size.
    pub fn control1_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control2` has; none if the numbers make no size.
    pub fn control2_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `control3` has; none if the numbers make no size.
    pub fn control3_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes(rows0: i32) -> Option<u64> {
        bytes(64, &[whole(rows0)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes(rows1: i32) -> Option<u64> {
        bytes(64, &[whole(rows1)])
    }

    /// So many bytes `positions2` has; none if the numbers make no size.
    pub fn positions2_bytes(rows2: i32) -> Option<u64> {
        bytes(64, &[whole(rows2)])
    }

    /// So many bytes `positions3` has; none if the numbers make no size.
    pub fn positions3_bytes(rows3: i32) -> Option<u64> {
        bytes(64, &[whole(rows3)])
    }

    /// So many bytes `drafts` has; none if the numbers make no size.
    pub fn drafts_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `room` has; none if the numbers make no size.
    pub fn room_bytes() -> Option<u64> {
        bytes(8, &[whole(1118400)])
    }

    /// So many bytes `tokens0` has; none if the numbers make no size.
    pub fn tokens0_bytes(rows0: i32) -> Option<u64> {
        bytes(64, &[whole(rows0)])
    }

    /// So many bytes `tokens1` has; none if the numbers make no size.
    pub fn tokens1_bytes(rows1: i32) -> Option<u64> {
        bytes(64, &[whole(rows1)])
    }

    /// So many bytes `tokens2` has; none if the numbers make no size.
    pub fn tokens2_bytes(rows2: i32) -> Option<u64> {
        bytes(64, &[whole(rows2)])
    }

    /// So many bytes `tokens3` has; none if the numbers make no size.
    pub fn tokens3_bytes(rows3: i32) -> Option<u64> {
        bytes(64, &[whole(rows3)])
    }

    /// So many bytes `kept0` has; none if the numbers make no size.
    pub fn kept0_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `kept1` has; none if the numbers make no size.
    pub fn kept1_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `kept2` has; none if the numbers make no size.
    pub fn kept2_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `kept3` has; none if the numbers make no size.
    pub fn kept3_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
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

    /// So many bytes `report0` has; none if the numbers make no size.
    pub fn report0_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `report1` has; none if the numbers make no size.
    pub fn report1_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `report2` has; none if the numbers make no size.
    pub fn report2_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `report3` has; none if the numbers make no size.
    pub fn report3_bytes() -> Option<u64> {
        bytes(32, &[whole(14)])
    }

    /// So many bytes `following0` has; none if the numbers make no size.
    pub fn following0_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `following1` has; none if the numbers make no size.
    pub fn following1_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `following2` has; none if the numbers make no size.
    pub fn following2_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `following3` has; none if the numbers make no size.
    pub fn following3_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `noise0` has; none if the numbers make no size.
    pub fn noise0_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `noise1` has; none if the numbers make no size.
    pub fn noise1_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `noise2` has; none if the numbers make no size.
    pub fn noise2_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `noise3` has; none if the numbers make no size.
    pub fn noise3_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `ctx_kept0` has; none if the numbers make no size.
    pub fn ctx_kept0_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ctx_kept1` has; none if the numbers make no size.
    pub fn ctx_kept1_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ctx_kept2` has; none if the numbers make no size.
    pub fn ctx_kept2_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ctx_kept3` has; none if the numbers make no size.
    pub fn ctx_kept3_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `ctx_positions0` has; none if the numbers make no size.
    pub fn ctx_positions0_bytes(rows0: i32) -> Option<u64> {
        bytes(64, &[whole(rows0)])
    }

    /// So many bytes `ctx_positions1` has; none if the numbers make no size.
    pub fn ctx_positions1_bytes(rows1: i32) -> Option<u64> {
        bytes(64, &[whole(rows1)])
    }

    /// So many bytes `ctx_positions2` has; none if the numbers make no size.
    pub fn ctx_positions2_bytes(rows2: i32) -> Option<u64> {
        bytes(64, &[whole(rows2)])
    }

    /// So many bytes `ctx_positions3` has; none if the numbers make no size.
    pub fn ctx_positions3_bytes(rows3: i32) -> Option<u64> {
        bytes(64, &[whole(rows3)])
    }

    /// So many bytes `ctx_angles0` has; none if the numbers make no size.
    pub fn ctx_angles0_bytes(rows0: i32) -> Option<u64> {
        bytes(32, &[whole(rows0), whole(64)])
    }

    /// So many bytes `ctx_angles1` has; none if the numbers make no size.
    pub fn ctx_angles1_bytes(rows1: i32) -> Option<u64> {
        bytes(32, &[whole(rows1), whole(64)])
    }

    /// So many bytes `ctx_angles2` has; none if the numbers make no size.
    pub fn ctx_angles2_bytes(rows2: i32) -> Option<u64> {
        bytes(32, &[whole(rows2), whole(64)])
    }

    /// So many bytes `ctx_angles3` has; none if the numbers make no size.
    pub fn ctx_angles3_bytes(rows3: i32) -> Option<u64> {
        bytes(32, &[whole(rows3), whole(64)])
    }

    /// So many bytes `ctx_arrived` has; none if the numbers make no size.
    pub fn ctx_arrived_bytes() -> Option<u64> {
        bytes(32, &[whole(3)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("chats", &[self.chats], 2..=4)?;
        range("rows", &[self.rows], 2..=8)?;
        range("rows0", &[self.rows0], 1..=6)?;
        range("rows1", &[self.rows1], 1..=6)?;
        range("rows2", &[self.rows2], 0..=6)?;
        range("rows3", &[self.rows3], 0..=6)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(), 16)?;
        self.rough.takes("rough", Self::rough_bytes(self.rows), 16)?;
        self.words.takes("words", Self::words_bytes(), 16)?;
        self.miss.takes("miss", Self::miss_bytes(), 16)?;
        self.control0.takes("control0", Self::control0_bytes(), 16)?;
        self.control1.takes("control1", Self::control1_bytes(), 16)?;
        self.control2.map_or(Ok(()), |spot| spot.takes("control2", Self::control2_bytes(), 16))?;
        self.control3.map_or(Ok(()), |spot| spot.takes("control3", Self::control3_bytes(), 16))?;
        self.positions0.takes("positions0", Self::positions0_bytes(self.rows0), 8)?;
        self.positions1.takes("positions1", Self::positions1_bytes(self.rows1), 8)?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(self.rows2), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(self.rows3), 8))?;
        self.drafts.takes("drafts", Self::drafts_bytes(self.rows), 4)?;
        self.room.takes("room", Self::room_bytes(), 16)?;
        self.tokens0.takes("tokens0", Self::tokens0_bytes(self.rows0), 8)?;
        self.tokens1.takes("tokens1", Self::tokens1_bytes(self.rows1), 8)?;
        self.tokens2.map_or(Ok(()), |spot| spot.takes("tokens2", Self::tokens2_bytes(self.rows2), 8))?;
        self.tokens3.map_or(Ok(()), |spot| spot.takes("tokens3", Self::tokens3_bytes(self.rows3), 8))?;
        self.kept0.takes("kept0", Self::kept0_bytes(), 4)?;
        self.kept1.takes("kept1", Self::kept1_bytes(), 4)?;
        self.kept2.map_or(Ok(()), |spot| spot.takes("kept2", Self::kept2_bytes(), 4))?;
        self.kept3.map_or(Ok(()), |spot| spot.takes("kept3", Self::kept3_bytes(), 4))?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.takes("meta1", Self::meta1_bytes(), 4)?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.report0.takes("report0", Self::report0_bytes(), 4)?;
        self.report1.takes("report1", Self::report1_bytes(), 4)?;
        self.report2.map_or(Ok(()), |spot| spot.takes("report2", Self::report2_bytes(), 4))?;
        self.report3.map_or(Ok(()), |spot| spot.takes("report3", Self::report3_bytes(), 4))?;
        self.following0.takes("following0", Self::following0_bytes(), 4)?;
        self.following1.takes("following1", Self::following1_bytes(), 4)?;
        self.following2.map_or(Ok(()), |spot| spot.takes("following2", Self::following2_bytes(), 4))?;
        self.following3.map_or(Ok(()), |spot| spot.takes("following3", Self::following3_bytes(), 4))?;
        self.noise0.takes("noise0", Self::noise0_bytes(), 4)?;
        self.noise1.takes("noise1", Self::noise1_bytes(), 4)?;
        self.noise2.map_or(Ok(()), |spot| spot.takes("noise2", Self::noise2_bytes(), 4))?;
        self.noise3.map_or(Ok(()), |spot| spot.takes("noise3", Self::noise3_bytes(), 4))?;
        self.ctx_kept0.takes("ctx_kept0", Self::ctx_kept0_bytes(), 4)?;
        self.ctx_kept1.takes("ctx_kept1", Self::ctx_kept1_bytes(), 4)?;
        self.ctx_kept2.map_or(Ok(()), |spot| spot.takes("ctx_kept2", Self::ctx_kept2_bytes(), 4))?;
        self.ctx_kept3.map_or(Ok(()), |spot| spot.takes("ctx_kept3", Self::ctx_kept3_bytes(), 4))?;
        self.ctx_positions0.takes("ctx_positions0", Self::ctx_positions0_bytes(self.rows0), 8)?;
        self.ctx_positions1.takes("ctx_positions1", Self::ctx_positions1_bytes(self.rows1), 8)?;
        self.ctx_positions2.map_or(Ok(()), |spot| spot.takes("ctx_positions2", Self::ctx_positions2_bytes(self.rows2), 8))?;
        self.ctx_positions3.map_or(Ok(()), |spot| spot.takes("ctx_positions3", Self::ctx_positions3_bytes(self.rows3), 8))?;
        self.ctx_angles0.takes("ctx_angles0", Self::ctx_angles0_bytes(self.rows0), 4)?;
        self.ctx_angles1.takes("ctx_angles1", Self::ctx_angles1_bytes(self.rows1), 4)?;
        self.ctx_angles2.map_or(Ok(()), |spot| spot.takes("ctx_angles2", Self::ctx_angles2_bytes(self.rows2), 4))?;
        self.ctx_angles3.map_or(Ok(()), |spot| spot.takes("ctx_angles3", Self::ctx_angles3_bytes(self.rows3), 4))?;
        self.ctx_arrived.takes("ctx_arrived", Self::ctx_arrived_bytes(), 4)?;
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
            Some((Use::In, "input", self.input.first(Self::input_bytes()))),
            Some((Use::In, "rough", self.rough.first(Self::rough_bytes(self.rows)))),
            Some((Use::In, "words", self.words.first(Self::words_bytes()))),
            Some((Use::In, "miss", self.miss.first(Self::miss_bytes()))),
            Some((Use::InOut, "control0", self.control0.first(Self::control0_bytes()))),
            Some((Use::In, "control1", self.control1.first(Self::control1_bytes()))),
            self.control2.map(|spot| (Use::In, "control2", spot.first(Self::control2_bytes()))),
            self.control3.map(|spot| (Use::In, "control3", spot.first(Self::control3_bytes()))),
            Some((Use::In, "positions0", self.positions0.first(Self::positions0_bytes(self.rows0)))),
            Some((Use::In, "positions1", self.positions1.first(Self::positions1_bytes(self.rows1)))),
            self.positions2.map(|spot| (Use::In, "positions2", spot.first(Self::positions2_bytes(self.rows2)))),
            self.positions3.map(|spot| (Use::In, "positions3", spot.first(Self::positions3_bytes(self.rows3)))),
            Some((Use::In, "drafts", self.drafts.first(Self::drafts_bytes(self.rows)))),
            Some((Use::Work, "room", self.room.first(Self::room_bytes()))),
            Some((Use::Out, "tokens0", self.tokens0.first(Self::tokens0_bytes(self.rows0)))),
            Some((Use::Out, "tokens1", self.tokens1.first(Self::tokens1_bytes(self.rows1)))),
            self.tokens2.map(|spot| (Use::Out, "tokens2", spot.first(Self::tokens2_bytes(self.rows2)))),
            self.tokens3.map(|spot| (Use::Out, "tokens3", spot.first(Self::tokens3_bytes(self.rows3)))),
            Some((Use::Out, "kept0", self.kept0.first(Self::kept0_bytes()))),
            Some((Use::Out, "kept1", self.kept1.first(Self::kept1_bytes()))),
            self.kept2.map(|spot| (Use::Out, "kept2", spot.first(Self::kept2_bytes()))),
            self.kept3.map(|spot| (Use::Out, "kept3", spot.first(Self::kept3_bytes()))),
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            Some((Use::In, "meta1", self.meta1.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::Out, "report0", self.report0.first(Self::report0_bytes()))),
            Some((Use::Out, "report1", self.report1.first(Self::report1_bytes()))),
            self.report2.map(|spot| (Use::Out, "report2", spot.first(Self::report2_bytes()))),
            self.report3.map(|spot| (Use::Out, "report3", spot.first(Self::report3_bytes()))),
            Some((Use::Out, "following0", self.following0.first(Self::following0_bytes()))),
            Some((Use::Out, "following1", self.following1.first(Self::following1_bytes()))),
            self.following2.map(|spot| (Use::Out, "following2", spot.first(Self::following2_bytes()))),
            self.following3.map(|spot| (Use::Out, "following3", spot.first(Self::following3_bytes()))),
            Some((Use::Out, "noise0", self.noise0.first(Self::noise0_bytes()))),
            Some((Use::Out, "noise1", self.noise1.first(Self::noise1_bytes()))),
            self.noise2.map(|spot| (Use::Out, "noise2", spot.first(Self::noise2_bytes()))),
            self.noise3.map(|spot| (Use::Out, "noise3", spot.first(Self::noise3_bytes()))),
            Some((Use::Out, "ctx_kept0", self.ctx_kept0.first(Self::ctx_kept0_bytes()))),
            Some((Use::Out, "ctx_kept1", self.ctx_kept1.first(Self::ctx_kept1_bytes()))),
            self.ctx_kept2.map(|spot| (Use::Out, "ctx_kept2", spot.first(Self::ctx_kept2_bytes()))),
            self.ctx_kept3.map(|spot| (Use::Out, "ctx_kept3", spot.first(Self::ctx_kept3_bytes()))),
            Some((Use::Out, "ctx_positions0", self.ctx_positions0.first(Self::ctx_positions0_bytes(self.rows0)))),
            Some((Use::Out, "ctx_positions1", self.ctx_positions1.first(Self::ctx_positions1_bytes(self.rows1)))),
            self.ctx_positions2.map(|spot| (Use::Out, "ctx_positions2", spot.first(Self::ctx_positions2_bytes(self.rows2)))),
            self.ctx_positions3.map(|spot| (Use::Out, "ctx_positions3", spot.first(Self::ctx_positions3_bytes(self.rows3)))),
            Some((Use::Out, "ctx_angles0", self.ctx_angles0.first(Self::ctx_angles0_bytes(self.rows0)))),
            Some((Use::Out, "ctx_angles1", self.ctx_angles1.first(Self::ctx_angles1_bytes(self.rows1)))),
            self.ctx_angles2.map(|spot| (Use::Out, "ctx_angles2", spot.first(Self::ctx_angles2_bytes(self.rows2)))),
            self.ctx_angles3.map(|spot| (Use::Out, "ctx_angles3", spot.first(Self::ctx_angles3_bytes(self.rows3)))),
            Some((Use::Out, "ctx_arrived", self.ctx_arrived.first(Self::ctx_arrived_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparkSiftConfirmMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparkSiftConfirmMany {
            status: ground.address(self.status)?,
            rank: self.rank,
            chats: self.chats,
            rows: self.rows,
            rows0: self.rows0,
            rows1: self.rows1,
            rows2: self.rows2,
            rows3: self.rows3,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            input: ground.address(self.input)?,
            rough: ground.address(self.rough)?,
            words: ground.address(self.words)?,
            miss: ground.address(self.miss)?,
            control0: ground.address(self.control0)?,
            control1: ground.address(self.control1)?,
            control2: self.control2.map_or(Ok(0), |spot| ground.address(spot))?,
            control3: self.control3.map_or(Ok(0), |spot| ground.address(spot))?,
            positions0: ground.address(self.positions0)?,
            positions1: ground.address(self.positions1)?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            drafts: ground.address(self.drafts)?,
            room: ground.address(self.room)?,
            tokens0: ground.address(self.tokens0)?,
            tokens1: ground.address(self.tokens1)?,
            tokens2: self.tokens2.map_or(Ok(0), |spot| ground.address(spot))?,
            tokens3: self.tokens3.map_or(Ok(0), |spot| ground.address(spot))?,
            kept0: ground.address(self.kept0)?,
            kept1: ground.address(self.kept1)?,
            kept2: self.kept2.map_or(Ok(0), |spot| ground.address(spot))?,
            kept3: self.kept3.map_or(Ok(0), |spot| ground.address(spot))?,
            meta0: ground.address(self.meta0)?,
            meta1: ground.address(self.meta1)?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            report0: ground.address(self.report0)?,
            report1: ground.address(self.report1)?,
            report2: self.report2.map_or(Ok(0), |spot| ground.address(spot))?,
            report3: self.report3.map_or(Ok(0), |spot| ground.address(spot))?,
            following0: ground.address(self.following0)?,
            following1: ground.address(self.following1)?,
            following2: self.following2.map_or(Ok(0), |spot| ground.address(spot))?,
            following3: self.following3.map_or(Ok(0), |spot| ground.address(spot))?,
            noise0: ground.address(self.noise0)?,
            noise1: ground.address(self.noise1)?,
            noise2: self.noise2.map_or(Ok(0), |spot| ground.address(spot))?,
            noise3: self.noise3.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_kept0: ground.address(self.ctx_kept0)?,
            ctx_kept1: ground.address(self.ctx_kept1)?,
            ctx_kept2: self.ctx_kept2.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_kept3: self.ctx_kept3.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_positions0: ground.address(self.ctx_positions0)?,
            ctx_positions1: ground.address(self.ctx_positions1)?,
            ctx_positions2: self.ctx_positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_positions3: self.ctx_positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_angles0: ground.address(self.ctx_angles0)?,
            ctx_angles1: ground.address(self.ctx_angles1)?,
            ctx_angles2: self.ctx_angles2.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_angles3: self.ctx_angles3.map_or(Ok(0), |spot| ground.address(spot))?,
            ctx_arrived: ground.address(self.ctx_arrived)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.spark_sift_confirm_many)(&raw, queue) }, of.why)
    }
}

/// Nano draft K,V and two groups of 64 signed index codes
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoKeys {
    /// 1..=4096
    pub rows: i32,
    /// 16..=1048576
    pub slots: i32,
    /// read: i32 [rows], at a multiple of 4. physical destination, -1 read only, -2 warmup
    pub places: Spot,
    /// read: half [rows][3072], at a multiple of 16
    pub input: Spot,
    /// read: half [rows][512], at a multiple of 16. K256 V256
    pub kv: Spot,
    /// read: half [rows][132], at a multiple of 16. index K128 and four signed projections
    pub raw: Spot,
    /// read: half [3072], at a multiple of 16
    pub qw: Spot,
    /// read: half [3072], at a multiple of 16
    pub qb: Spot,
    /// read: half [128], at a multiple of 16
    pub kw: Spot,
    /// read: half [128], at a multiple of 16
    pub kb: Spot,
    /// written: half [rows][3072], at a multiple of 16
    pub normalized: Spot,
    /// read and written: u32 [slots][290], at a multiple of 4. FP16 K,V, INT8 index and two FP32 scales
    pub cache: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoKeys {
    rows: i32,
    slots: i32,
    places: u64,
    input: u64,
    kv: u64,
    raw: u64,
    qw: u64,
    qb: u64,
    kw: u64,
    kb: u64,
    normalized: u64,
    cache: u64,
}
const _: () = assert!(size_of::<RawNanoKeys>() == 88 && std::mem::offset_of!(RawNanoKeys, cache) == 80);

impl NanoKeys {
    pub const NAME: &'static str = "draft_nano_keys";

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(132)])
    }

    /// So many bytes `qw` has; none if the numbers make no size.
    pub fn qw_bytes() -> Option<u64> {
        bytes(16, &[whole(3072)])
    }

    /// So many bytes `qb` has; none if the numbers make no size.
    pub fn qb_bytes() -> Option<u64> {
        bytes(16, &[whole(3072)])
    }

    /// So many bytes `kw` has; none if the numbers make no size.
    pub fn kw_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `kb` has; none if the numbers make no size.
    pub fn kb_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `normalized` has; none if the numbers make no size.
    pub fn normalized_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(290)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("slots", &[self.slots], 16..=1048576)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.kv.takes("kv", Self::kv_bytes(self.rows), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.rows), 16)?;
        self.qw.takes("qw", Self::qw_bytes(), 16)?;
        self.qb.takes("qb", Self::qb_bytes(), 16)?;
        self.kw.takes("kw", Self::kw_bytes(), 16)?;
        self.kb.takes("kb", Self::kb_bytes(), 16)?;
        self.normalized.takes("normalized", Self::normalized_bytes(self.rows), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "kv", self.kv.first(Self::kv_bytes(self.rows))),
            (Use::In, "raw", self.raw.first(Self::raw_bytes(self.rows))),
            (Use::In, "qw", self.qw.first(Self::qw_bytes())),
            (Use::In, "qb", self.qb.first(Self::qb_bytes())),
            (Use::In, "kw", self.kw.first(Self::kw_bytes())),
            (Use::In, "kb", self.kb.first(Self::kb_bytes())),
            (Use::Out, "normalized", self.normalized.first(Self::normalized_bytes(self.rows))),
            (Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.slots))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoKeys> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoKeys {
            rows: self.rows,
            slots: self.slots,
            places: ground.address(self.places)?,
            input: ground.address(self.input)?,
            kv: ground.address(self.kv)?,
            raw: ground.address(self.raw)?,
            qw: ground.address(self.qw)?,
            qb: ground.address(self.qb)?,
            kw: ground.address(self.kw)?,
            kb: ground.address(self.kb)?,
            normalized: ground.address(self.normalized)?,
            cache: ground.address(self.cache)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_keys)(&raw, queue) }, of.why)
    }
}

/// Nano proposal attention on private INT8-indexed pages
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoSearch {
    /// 1..=24
    pub rows: i32,
    /// 4..=8
    pub heads: i32,
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// 1..=24
    pub chats: i32,
    /// read: i32 [rows][2], at a multiple of 4. slot, absolute position p. slot -1 zero output
    pub where_at: Spot,
    /// read: i32 [chats][pages], at a multiple of 4. physical page for each logical page
    pub table: Spot,
    /// read: half [rows][heads][256], at a multiple of 16
    pub q: Spot,
    /// read: half [rows][4][128], at a multiple of 16
    pub iq: Spot,
    /// read: half [rows][132], at a multiple of 16
    pub raw: Spot,
    /// read: u32 [slots][290], at a multiple of 4
    pub cache: Spot,
    /// work space: i32 [rows][2048], at a multiple of 4
    pub picked: Spot,
    /// work space: f32 [rows][2048], at a multiple of 4
    pub scores: Spot,
    /// written: half [rows][heads][256], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoSearch {
    rows: i32,
    heads: i32,
    pages: i32,
    slots: i32,
    chats: i32,
    where_at: u64,
    table: u64,
    q: u64,
    iq: u64,
    raw: u64,
    cache: u64,
    picked: u64,
    scores: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoSearch>() == 96 && std::mem::offset_of!(RawNanoSearch, output) == 88);

impl NanoSearch {
    pub const NAME: &'static str = "draft_nano_search";

    /// So many bytes `where_at` has; none if the numbers make no size.
    pub fn where_at_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(chats: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(pages)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(256)])
    }

    /// So many bytes `iq` has; none if the numbers make no size.
    pub fn iq_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4), whole(128)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(132)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(290)])
    }

    /// So many bytes `picked` has; none if the numbers make no size.
    pub fn picked_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=24)?;
        range("heads", &[self.heads], 4..=8)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        range("chats", &[self.chats], 1..=24)?;
        self.where_at.takes("where_at", Self::where_at_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.chats, self.pages), 4)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.iq.takes("iq", Self::iq_bytes(self.rows), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.rows), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 4)?;
        self.picked.takes("picked", Self::picked_bytes(self.rows), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "where_at", self.where_at.first(Self::where_at_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.chats, self.pages))),
            (Use::In, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::In, "iq", self.iq.first(Self::iq_bytes(self.rows))),
            (Use::In, "raw", self.raw.first(Self::raw_bytes(self.rows))),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::Work, "picked", self.picked.first(Self::picked_bytes(self.rows))),
            (Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoSearch> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoSearch {
            rows: self.rows,
            heads: self.heads,
            pages: self.pages,
            slots: self.slots,
            chats: self.chats,
            where_at: ground.address(self.where_at)?,
            table: ground.address(self.table)?,
            q: ground.address(self.q)?,
            iq: ground.address(self.iq)?,
            raw: ground.address(self.raw)?,
            cache: ground.address(self.cache)?,
            picked: ground.address(self.picked)?,
            scores: ground.address(self.scores)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_search)(&raw, queue) }, of.why)
    }
}

/// Qwen4's draft masks by four-bit codes, then 640 full scores per mask and shard
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenScreen {
    /// 0..=3
    pub rank: i32,
    /// 1..=64
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: half [62080][2048], at a multiple of 16
    pub matrix: Spot,
    /// read: u8 [80][97][16][512], at a multiple of 16
    pub codes: Spot,
    /// read: f32 [62080], at a multiple of 16
    pub scales: Spot,
    /// written: i32 [rows][160][4], at a multiple of 16
    pub selected: Spot,
    /// written: half [rows][62080], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenScreen {
    rank: i32,
    rows: i32,
    input: u64,
    matrix: u64,
    codes: u64,
    scales: u64,
    selected: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenScreen>() == 56 && std::mem::offset_of!(RawQwenScreen, output) == 48);

impl QwenScreen {
    pub const NAME: &'static str = "draft_qwen_screen";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(62080), whole(2048)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(8, &[whole(80), whole(97), whole(16), whole(512)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(32, &[whole(62080)])
    }

    /// So many bytes `selected` has; none if the numbers make no size.
    pub fn selected_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(160), whole(4)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(62080)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=64)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.selected.takes("selected", Self::selected_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::Out, "selected", self.selected.first(Self::selected_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenScreen> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenScreen {
            rank: self.rank,
            rows: self.rows,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            selected: ground.address(self.selected)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_screen)(&raw, queue) }, of.why)
    }
}

/// Qwen4 second filter, BF16 residual and normalization across whole chat blocks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenJoin {
    /// 2..=32
    pub rows: i32,
    /// 2..=8
    pub block: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: half [rows][2][2][128], at a multiple of 16
    pub delta: Spot,
    /// read: half [2][2][2048], at a multiple of 16
    pub base: Spot,
    /// read: f32 [rows], at a multiple of 4; may be missing
    pub restore: Option<Spot>,
    /// read: half [2048], at a multiple of 16
    pub weight: Spot,
    /// read and written: f32 [rows][2048], at a multiple of 16
    pub past: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenJoin {
    rows: i32,
    block: i32,
    input: u64,
    delta: u64,
    base: u64,
    restore: u64,
    weight: u64,
    past: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenJoin>() == 64 && std::mem::offset_of!(RawQwenJoin, output) == 56);

impl QwenJoin {
    pub const NAME: &'static str = "draft_qwen_join";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `delta` has; none if the numbers make no size.
    pub fn delta_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2), whole(2), whole(128)])
    }

    /// So many bytes `base` has; none if the numbers make no size.
    pub fn base_bytes() -> Option<u64> {
        bytes(16, &[whole(2), whole(2), whole(2048)])
    }

    /// So many bytes `restore` has; none if the numbers make no size.
    pub fn restore_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(2048)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 2..=32)?;
        range("block", &[self.block], 2..=8)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.delta.takes("delta", Self::delta_bytes(self.rows), 16)?;
        self.base.takes("base", Self::base_bytes(), 16)?;
        self.restore.map_or(Ok(()), |spot| spot.takes("restore", Self::restore_bytes(self.rows), 4))?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows)))),
            Some((Use::In, "delta", self.delta.first(Self::delta_bytes(self.rows)))),
            Some((Use::In, "base", self.base.first(Self::base_bytes()))),
            self.restore.map(|spot| (Use::In, "restore", spot.first(Self::restore_bytes(self.rows)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes()))),
            Some((Use::InOut, "past", self.past.first(Self::past_bytes(self.rows)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenJoin> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenJoin {
            rows: self.rows,
            block: self.block,
            input: ground.address(self.input)?,
            delta: ground.address(self.delta)?,
            base: ground.address(self.base)?,
            restore: self.restore.map_or(Ok(0), |spot| ground.address(spot))?,
            weight: ground.address(self.weight)?,
            past: ground.address(self.past)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_join)(&raw, queue) }, of.why)
    }
}

/// Qwen4 drafts a chain for each writer from up to sixteen masks on four cards
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPick {
    /// 0..=3
    pub rank: i32,
    /// 1..=16
    pub chats: i32,
    /// 1..=7
    pub steps: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 16],
    /// 0..=1
    pub guessed: [i32; 16],
    /// 4..=1073741824
    pub stride: i32,
    /// 0..=1073741820
    pub anchor: i32,
    /// 0..=1073741820
    pub extra: i32,
    /// 32..=1073741824
    pub pitch: i32,
    /// 0..=1073741792
    pub dice: i32,
    /// 144..=1048576
    pub answered: i32,
    pub sharp: f32,
    pub luck: f32,
    pub tail: f32,
    pub miss: f32,
    pub warm: f32,
    pub deeper: f32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [1087488], at a multiple of 16
    pub post0: Spot,
    /// read and written: u8 [1087488], at a multiple of 16
    pub post1: Spot,
    /// read and written: u8 [1087488], at a multiple of 16
    pub post2: Spot,
    /// read and written: u8 [1087488], at a multiple of 16
    pub post3: Spot,
    /// read and written: u8 [4352], at a multiple of 16
    pub work: Spot,
    /// read: half [chats][steps + 1][2048], at a multiple of 16
    pub input: Spot,
    /// read: half [62080][2048], at a multiple of 16
    pub matrix: Spot,
    /// read: u8 [62080][128], at a multiple of 16
    pub signs: Spot,
    /// read: f32 [62080], at a multiple of 16
    pub means: Spot,
    /// read: u8 [62080][1024], at a multiple of 16
    pub codes: Spot,
    /// read: f32 [62080], at a multiple of 16
    pub scales: Spot,
    /// read: half [64][2048], at a multiple of 16
    pub projection: Spot,
    /// read: half [62080][256], at a multiple of 16
    pub before: Spot,
    /// read: half [62080][256], at a multiple of 16
    pub after: Spot,
    /// read: u8 [slots][stride], at a multiple of 4
    pub sheets: Spot,
    /// read: u8 [slots][pitch], at a multiple of 4
    pub letters: Spot,
    /// read and written: u8 [slots][answered], at a multiple of 4
    pub answers: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPick {
    rank: i32,
    chats: i32,
    steps: i32,
    slots: i32,
    which: [i32; 16],
    guessed: [i32; 16],
    stride: i32,
    anchor: i32,
    extra: i32,
    pitch: i32,
    dice: i32,
    answered: i32,
    sharp: f32,
    luck: f32,
    tail: f32,
    miss: f32,
    warm: f32,
    deeper: f32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    work: u64,
    input: u64,
    matrix: u64,
    signs: u64,
    means: u64,
    codes: u64,
    scales: u64,
    projection: u64,
    before: u64,
    after: u64,
    sheets: u64,
    letters: u64,
    answers: u64,
}
const _: () = assert!(size_of::<RawQwenPick>() == 336 && std::mem::offset_of!(RawQwenPick, answers) == 328);

impl QwenPick {
    pub const NAME: &'static str = "draft_qwen_pick";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post0` has; none if the numbers make no size.
    pub fn post0_bytes() -> Option<u64> {
        bytes(8, &[whole(1087488)])
    }

    /// So many bytes `post1` has; none if the numbers make no size.
    pub fn post1_bytes() -> Option<u64> {
        bytes(8, &[whole(1087488)])
    }

    /// So many bytes `post2` has; none if the numbers make no size.
    pub fn post2_bytes() -> Option<u64> {
        bytes(8, &[whole(1087488)])
    }

    /// So many bytes `post3` has; none if the numbers make no size.
    pub fn post3_bytes() -> Option<u64> {
        bytes(8, &[whole(1087488)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(4352)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(16, &[whole(chats), plus(whole(steps), whole(1)), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(62080), whole(2048)])
    }

    /// So many bytes `signs` has; none if the numbers make no size.
    pub fn signs_bytes() -> Option<u64> {
        bytes(8, &[whole(62080), whole(128)])
    }

    /// So many bytes `means` has; none if the numbers make no size.
    pub fn means_bytes() -> Option<u64> {
        bytes(32, &[whole(62080)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(8, &[whole(62080), whole(1024)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(32, &[whole(62080)])
    }

    /// So many bytes `projection` has; none if the numbers make no size.
    pub fn projection_bytes() -> Option<u64> {
        bytes(16, &[whole(64), whole(2048)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes() -> Option<u64> {
        bytes(16, &[whole(62080), whole(256)])
    }

    /// So many bytes `after` has; none if the numbers make no size.
    pub fn after_bytes() -> Option<u64> {
        bytes(16, &[whole(62080), whole(256)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `letters` has; none if the numbers make no size.
    pub fn letters_bytes(slots: i32, pitch: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(pitch)])
    }

    /// So many bytes `answers` has; none if the numbers make no size.
    pub fn answers_bytes(slots: i32, answered: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(answered)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("chats", &[self.chats], 1..=16)?;
        range("steps", &[self.steps], 1..=7)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("guessed", &self.guessed, 0..=1)?;
        range("stride", &[self.stride], 4..=1073741824)?;
        range("anchor", &[self.anchor], 0..=1073741820)?;
        range("extra", &[self.extra], 0..=1073741820)?;
        range("pitch", &[self.pitch], 32..=1073741824)?;
        range("dice", &[self.dice], 0..=1073741792)?;
        range("answered", &[self.answered], 144..=1048576)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(self.chats, self.steps), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.signs.takes("signs", Self::signs_bytes(), 16)?;
        self.means.takes("means", Self::means_bytes(), 16)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.projection.takes("projection", Self::projection_bytes(), 16)?;
        self.before.takes("before", Self::before_bytes(), 16)?;
        self.after.takes("after", Self::after_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 4)?;
        self.letters.takes("letters", Self::letters_bytes(self.slots, self.pitch), 4)?;
        self.answers.takes("answers", Self::answers_bytes(self.slots, self.answered), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post0", self.post0.first(Self::post0_bytes())),
            (Use::InOut, "post1", self.post1.first(Self::post1_bytes())),
            (Use::InOut, "post2", self.post2.first(Self::post2_bytes())),
            (Use::InOut, "post3", self.post3.first(Self::post3_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "input", self.input.first(Self::input_bytes(self.chats, self.steps))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "signs", self.signs.first(Self::signs_bytes())),
            (Use::In, "means", self.means.first(Self::means_bytes())),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::In, "projection", self.projection.first(Self::projection_bytes())),
            (Use::In, "before", self.before.first(Self::before_bytes())),
            (Use::In, "after", self.after.first(Self::after_bytes())),
            (Use::In, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
            (Use::In, "letters", self.letters.first(Self::letters_bytes(self.slots, self.pitch))),
            (Use::InOut, "answers", self.answers.first(Self::answers_bytes(self.slots, self.answered))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPick> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPick {
            rank: self.rank,
            chats: self.chats,
            steps: self.steps,
            slots: self.slots,
            which: self.which,
            guessed: self.guessed,
            stride: self.stride,
            anchor: self.anchor,
            extra: self.extra,
            pitch: self.pitch,
            dice: self.dice,
            answered: self.answered,
            sharp: self.sharp,
            luck: self.luck,
            tail: self.tail,
            miss: self.miss,
            warm: self.warm,
            deeper: self.deeper,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            work: ground.address(self.work)?,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            signs: ground.address(self.signs)?,
            means: ground.address(self.means)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            projection: ground.address(self.projection)?,
            before: ground.address(self.before)?,
            after: ground.address(self.after)?,
            sheets: ground.address(self.sheets)?,
            letters: ground.address(self.letters)?,
            answers: ground.address(self.answers)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_pick)(&raw, queue) }, of.why)
    }
}

/// Qwen4 drafts a chain for each writer from up to sixteen masks on one card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPickOne {
    /// 1..=16
    pub chats: i32,
    /// 1..=7
    pub steps: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 16],
    /// 0..=1
    pub guessed: [i32; 16],
    /// 4..=1073741824
    pub stride: i32,
    /// 0..=1073741820
    pub anchor: i32,
    /// 0..=1073741820
    pub extra: i32,
    /// 32..=1073741824
    pub pitch: i32,
    /// 0..=1073741792
    pub dice: i32,
    /// 144..=1048576
    pub answered: i32,
    pub sharp: f32,
    pub luck: f32,
    pub tail: f32,
    pub miss: f32,
    pub warm: f32,
    pub deeper: f32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [1087488], at a multiple of 16
    pub post: Spot,
    /// read and written: u8 [4352], at a multiple of 16
    pub work: Spot,
    /// read: half [chats][steps + 1][2048], at a multiple of 16
    pub input: Spot,
    /// read: half [248320][2048], at a multiple of 16
    pub matrix: Spot,
    /// read: u8 [248320][128], at a multiple of 16
    pub signs: Spot,
    /// read: f32 [248320], at a multiple of 16
    pub means: Spot,
    /// read: u8 [248320][1024], at a multiple of 16
    pub codes: Spot,
    /// read: f32 [248320], at a multiple of 16
    pub scales: Spot,
    /// read: half [256][2048], at a multiple of 16
    pub projection: Spot,
    /// read: half [248320][256], at a multiple of 16
    pub before: Spot,
    /// read: half [248320][256], at a multiple of 16
    pub after: Spot,
    /// read: u8 [slots][stride], at a multiple of 4
    pub sheets: Spot,
    /// read: u8 [slots][pitch], at a multiple of 4
    pub letters: Spot,
    /// read and written: u8 [slots][answered], at a multiple of 4
    pub answers: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPickOne {
    chats: i32,
    steps: i32,
    slots: i32,
    which: [i32; 16],
    guessed: [i32; 16],
    stride: i32,
    anchor: i32,
    extra: i32,
    pitch: i32,
    dice: i32,
    answered: i32,
    sharp: f32,
    luck: f32,
    tail: f32,
    miss: f32,
    warm: f32,
    deeper: f32,
    state: u64,
    post: u64,
    work: u64,
    input: u64,
    matrix: u64,
    signs: u64,
    means: u64,
    codes: u64,
    scales: u64,
    projection: u64,
    before: u64,
    after: u64,
    sheets: u64,
    letters: u64,
    answers: u64,
}
const _: () = assert!(size_of::<RawQwenPickOne>() == 312 && std::mem::offset_of!(RawQwenPickOne, answers) == 304);

impl QwenPickOne {
    pub const NAME: &'static str = "draft_qwen_pick_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(1087488)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(4352)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(chats: i32, steps: i32) -> Option<u64> {
        bytes(16, &[whole(chats), plus(whole(steps), whole(1)), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(2048)])
    }

    /// So many bytes `signs` has; none if the numbers make no size.
    pub fn signs_bytes() -> Option<u64> {
        bytes(8, &[whole(248320), whole(128)])
    }

    /// So many bytes `means` has; none if the numbers make no size.
    pub fn means_bytes() -> Option<u64> {
        bytes(32, &[whole(248320)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(8, &[whole(248320), whole(1024)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(32, &[whole(248320)])
    }

    /// So many bytes `projection` has; none if the numbers make no size.
    pub fn projection_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(2048)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(256)])
    }

    /// So many bytes `after` has; none if the numbers make no size.
    pub fn after_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(256)])
    }

    /// So many bytes `sheets` has; none if the numbers make no size.
    pub fn sheets_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `letters` has; none if the numbers make no size.
    pub fn letters_bytes(slots: i32, pitch: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(pitch)])
    }

    /// So many bytes `answers` has; none if the numbers make no size.
    pub fn answers_bytes(slots: i32, answered: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(answered)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 1..=16)?;
        range("steps", &[self.steps], 1..=7)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("guessed", &self.guessed, 0..=1)?;
        range("stride", &[self.stride], 4..=1073741824)?;
        range("anchor", &[self.anchor], 0..=1073741820)?;
        range("extra", &[self.extra], 0..=1073741820)?;
        range("pitch", &[self.pitch], 32..=1073741824)?;
        range("dice", &[self.dice], 0..=1073741792)?;
        range("answered", &[self.answered], 144..=1048576)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(self.chats, self.steps), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.signs.takes("signs", Self::signs_bytes(), 16)?;
        self.means.takes("means", Self::means_bytes(), 16)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.projection.takes("projection", Self::projection_bytes(), 16)?;
        self.before.takes("before", Self::before_bytes(), 16)?;
        self.after.takes("after", Self::after_bytes(), 16)?;
        self.sheets.takes("sheets", Self::sheets_bytes(self.slots, self.stride), 4)?;
        self.letters.takes("letters", Self::letters_bytes(self.slots, self.pitch), 4)?;
        self.answers.takes("answers", Self::answers_bytes(self.slots, self.answered), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post", self.post.first(Self::post_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::In, "input", self.input.first(Self::input_bytes(self.chats, self.steps))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "signs", self.signs.first(Self::signs_bytes())),
            (Use::In, "means", self.means.first(Self::means_bytes())),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::In, "projection", self.projection.first(Self::projection_bytes())),
            (Use::In, "before", self.before.first(Self::before_bytes())),
            (Use::In, "after", self.after.first(Self::after_bytes())),
            (Use::In, "sheets", self.sheets.first(Self::sheets_bytes(self.slots, self.stride))),
            (Use::In, "letters", self.letters.first(Self::letters_bytes(self.slots, self.pitch))),
            (Use::InOut, "answers", self.answers.first(Self::answers_bytes(self.slots, self.answered))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPickOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPickOne {
            chats: self.chats,
            steps: self.steps,
            slots: self.slots,
            which: self.which,
            guessed: self.guessed,
            stride: self.stride,
            anchor: self.anchor,
            extra: self.extra,
            pitch: self.pitch,
            dice: self.dice,
            answered: self.answered,
            sharp: self.sharp,
            luck: self.luck,
            tail: self.tail,
            miss: self.miss,
            warm: self.warm,
            deeper: self.deeper,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            work: ground.address(self.work)?,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            signs: ground.address(self.signs)?,
            means: ground.address(self.means)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            projection: ground.address(self.projection)?,
            before: ground.address(self.before)?,
            after: ground.address(self.after)?,
            sheets: ground.address(self.sheets)?,
            letters: ground.address(self.letters)?,
            answers: ground.address(self.answers)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_pick_one)(&raw, queue) }, of.why)
    }
}

/// DFlash anchors and masks from the same FP16 word table as the target
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeginHalf {
    /// 1..=16
    pub chats: i32,
    /// 2..=16
    pub block: i32,
    /// read: i32 [chats], at a multiple of 4
    pub anchor: Spot,
    /// read: half [202240][6656], at a multiple of 16
    pub table: Spot,
    /// read: half [6656], at a multiple of 16
    pub weight: Spot,
    /// written: f32 [chats * block][6656], at a multiple of 4
    pub past: Spot,
    /// written: half [chats * block][6656], at a multiple of 16
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawBeginHalf {
    chats: i32,
    block: i32,
    anchor: u64,
    table: u64,
    weight: u64,
    past: u64,
    hidden: u64,
}
const _: () = assert!(size_of::<RawBeginHalf>() == 48 && std::mem::offset_of!(RawBeginHalf, hidden) == 40);

impl BeginHalf {
    pub const NAME: &'static str = "draft_begin_half";

    /// So many bytes `anchor` has; none if the numbers make no size.
    pub fn anchor_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[whole(chats)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(16, &[whole(202240), whole(6656)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(6656)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(chats: i32, block: i32) -> Option<u64> {
        bytes(16, &[times(whole(chats), whole(block)), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 1..=16)?;
        range("block", &[self.block], 2..=16)?;
        self.anchor.takes("anchor", Self::anchor_bytes(self.chats), 4)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.chats, self.block), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.chats, self.block), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "anchor", self.anchor.first(Self::anchor_bytes(self.chats))),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::Out, "past", self.past.first(Self::past_bytes(self.chats, self.block))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.chats, self.block))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawBeginHalf> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawBeginHalf {
            chats: self.chats,
            block: self.block,
            anchor: ground.address(self.anchor)?,
            table: ground.address(self.table)?,
            weight: ground.address(self.weight)?,
            past: ground.address(self.past)?,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Draft, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.begin_half)(&raw, queue) }, of.why)
    }
}
