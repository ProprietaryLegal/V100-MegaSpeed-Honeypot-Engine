// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/attention/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Attention {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    round_window: unsafe extern "C" fn(*const RawRoundWindow, Handle) -> i32,
    round_all: unsafe extern "C" fn(*const RawRoundAll, Handle) -> i32,
    rounds_window: unsafe extern "C" fn(*const RawRoundsWindow, Handle) -> i32,
    rounds_all: unsafe extern "C" fn(*const RawRoundsAll, Handle) -> i32,
    keep_window: unsafe extern "C" fn(*const RawKeepWindow, Handle) -> i32,
    keep_all: unsafe extern "C" fn(*const RawKeepAll, Handle) -> i32,
    prompt_window: unsafe extern "C" fn(*const RawPromptWindow, Handle) -> i32,
    prompt_all: unsafe extern "C" fn(*const RawPromptAll, Handle) -> i32,
    indexed: unsafe extern "C" fn(*const RawIndexed, Handle) -> i32,
    index_keys: unsafe extern "C" fn(*const RawIndexKeys, Handle) -> i32,
    nano_read: unsafe extern "C" fn(*const RawNanoRead, Handle) -> i32,
    nano_read_raw: unsafe extern "C" fn(*const RawNanoReadRaw, Handle) -> i32,
    nano_read_tp: unsafe extern "C" fn(*const RawNanoReadTp, Handle) -> i32,
    nano_read_rank: unsafe extern "C" fn(*const RawNanoReadRank, Handle) -> i32,
    nano_read_long: unsafe extern "C" fn(*const RawNanoReadLong, Handle) -> i32,
    nano_pass: unsafe extern "C" fn(*const RawNanoPass, Handle) -> i32,
    nano_pass_asks: unsafe extern "C" fn(*const RawNanoPassAsks, Handle) -> i32,
    sparse_mqa: unsafe extern "C" fn(*const RawSparseMqa, Handle) -> i32,
    latent_ask: unsafe extern "C" fn(*const RawLatentAsk, Handle) -> i32,
    latent_round_ask: unsafe extern "C" fn(*const RawLatentRoundAsk, Handle) -> i32,
    latent_prompt_ask: unsafe extern "C" fn(*const RawLatentPromptAsk, Handle) -> i32,
    latent_split: unsafe extern "C" fn(*const RawLatentSplit, Handle) -> i32,
    latent_query: unsafe extern "C" fn(*const RawLatentQuery, Handle) -> i32,
    latent_queries: unsafe extern "C" fn(*const RawLatentQueries, Handle) -> i32,
    latent_groups: unsafe extern "C" fn(*const RawLatentGroups, Handle) -> i32,
    latent_back: unsafe extern "C" fn(*const RawLatentBack, Handle) -> i32,
    latent_engram: unsafe extern "C" fn(*const RawLatentEngram, Handle) -> i32,
    eight_split: unsafe extern "C" fn(*const RawEightSplit, Handle) -> i32,
    eight_solo: unsafe extern "C" fn(*const RawEightSolo, Handle) -> i32,
    eight_query: unsafe extern "C" fn(*const RawEightQuery, Handle) -> i32,
    eight_groups: unsafe extern "C" fn(*const RawEightGroups, Handle) -> i32,
    eight_back: unsafe extern "C" fn(*const RawEightBack, Handle) -> i32,
    eight_engram: unsafe extern "C" fn(*const RawEightEngram, Handle) -> i32,
    latent_pair: unsafe extern "C" fn(*const RawLatentPair, Handle) -> i32,
    latent_single: unsafe extern "C" fn(*const RawLatentSingle, Handle) -> i32,
    latent_prompt_pair: unsafe extern "C" fn(*const RawLatentPromptPair, Handle) -> i32,
    latent_prompt_single: unsafe extern "C" fn(*const RawLatentPromptSingle, Handle) -> i32,
    latent_store: unsafe extern "C" fn(*const RawLatentStore, Handle) -> i32,
    latent_near: unsafe extern "C" fn(*const RawLatentNear, Handle) -> i32,
    latent_read: unsafe extern "C" fn(*const RawLatentRead, Handle) -> i32,
    latent_seek: unsafe extern "C" fn(*const RawLatentSeek, Handle) -> i32,
    latent_own: unsafe extern "C" fn(*const RawLatentOwn, Handle) -> i32,
    latent_send: unsafe extern "C" fn(*const RawLatentSend, Handle) -> i32,
    latent_contend: unsafe extern "C" fn(*const RawLatentContend, Handle) -> i32,
    latent_best: unsafe extern "C" fn(*const RawLatentBest, Handle) -> i32,
    latent_best_remap: unsafe extern "C" fn(*const RawLatentBestRemap, Handle) -> i32,
    latent_wide: unsafe extern "C" fn(*const RawLatentWide, Handle) -> i32,
    latent_norm128: unsafe extern "C" fn(*const RawLatentNorm128, Handle) -> i32,
    latent_norm512: unsafe extern "C" fn(*const RawLatentNorm512, Handle) -> i32,
    latent_norm1280: unsafe extern "C" fn(*const RawLatentNorm1280, Handle) -> i32,
    latent_window: unsafe extern "C" fn(*const RawLatentWindow, Handle) -> i32,
    latent_few: unsafe extern "C" fn(*const RawLatentFew, Handle) -> i32,
    latent_scores: unsafe extern "C" fn(*const RawLatentScores, Handle) -> i32,
    latent_values: unsafe extern "C" fn(*const RawLatentValues, Handle) -> i32,
    latent_publish: unsafe extern "C" fn(*const RawLatentPublish, Handle) -> i32,
    latent_clear: unsafe extern "C" fn(*const RawLatentClear, Handle) -> i32,
    latent_high: unsafe extern "C" fn(*const RawLatentHigh, Handle) -> i32,
    latent_low: unsafe extern "C" fn(*const RawLatentLow, Handle) -> i32,
    latent_counts: unsafe extern "C" fn(*const RawLatentCounts, Handle) -> i32,
    latent_pick: unsafe extern "C" fn(*const RawLatentPick, Handle) -> i32,
    latent_pack: unsafe extern "C" fn(*const RawLatentPack, Handle) -> i32,
    latent_place: unsafe extern "C" fn(*const RawLatentPlace, Handle) -> i32,
    latent_push: unsafe extern "C" fn(*const RawLatentPush, Handle) -> i32,
    latent_take: unsafe extern "C" fn(*const RawLatentTake, Handle) -> i32,
    latent_long: unsafe extern "C" fn(*const RawLatentLong, Handle) -> i32,
    latent_cut: unsafe extern "C" fn(*const RawLatentCut, Handle) -> i32,
    latent_blocks: unsafe extern "C" fn(*const RawLatentBlocks, Handle) -> i32,
    latent_refine: unsafe extern "C" fn(*const RawLatentRefine, Handle) -> i32,
    latent_fp8: unsafe extern "C" fn(*const RawLatentFp8, Handle) -> i32,
    latent_window32: unsafe extern "C" fn(*const RawLatentWindow32, Handle) -> i32,
    latent_values32: unsafe extern "C" fn(*const RawLatentValues32, Handle) -> i32,
    latent: unsafe extern "C" fn(*const RawLatent, Handle) -> i32,
    compress: unsafe extern "C" fn(*const RawCompress, Handle) -> i32,
    select: unsafe extern "C" fn(*const RawSelect, Handle) -> i32,
    attend: unsafe extern "C" fn(*const RawAttend, Handle) -> i32,
    latent_frame: unsafe extern "C" fn(*const RawLatentFrame, Handle) -> i32,
    latent_scan: unsafe extern "C" fn(*const RawLatentScan, Handle) -> i32,
    latent_sum: unsafe extern "C" fn(*const RawLatentSum, Handle) -> i32,
    latent_post: unsafe extern "C" fn(*const RawLatentPost, Handle) -> i32,
    latent_remap: unsafe extern "C" fn(*const RawLatentRemap, Handle) -> i32,
    latent_mixed: unsafe extern "C" fn(*const RawLatentMixed, Handle) -> i32,
    eight_mixed: unsafe extern "C" fn(*const RawEightMixed, Handle) -> i32,
    eight_near: unsafe extern "C" fn(*const RawEightNear, Handle) -> i32,
    latent_attend: unsafe extern "C" fn(*const RawLatentAttend, Handle) -> i32,
    latent_raw: unsafe extern "C" fn(*const RawLatentRaw, Handle) -> i32,
    latent_clock: unsafe extern "C" fn(*const RawLatentClock, Handle) -> i32,
    eight_clock: unsafe extern "C" fn(*const RawEightClock, Handle) -> i32,
    latent_finish: unsafe extern "C" fn(*const RawLatentFinish, Handle) -> i32,
    latent_solo: unsafe extern "C" fn(*const RawLatentSolo, Handle) -> i32,
    latent_reset: unsafe extern "C" fn(*const RawLatentReset, Handle) -> i32,
    latent_append: unsafe extern "C" fn(*const RawLatentAppend, Handle) -> i32,
    latent_seek_mixed: unsafe extern "C" fn(*const RawLatentSeekMixed, Handle) -> i32,
    latent_index_clock: unsafe extern "C" fn(*const RawLatentIndexClock, Handle) -> i32,
    eight_index_ask: unsafe extern "C" fn(*const RawEightIndexAsk, Handle) -> i32,
    latent_share: unsafe extern "C" fn(*const RawLatentShare, Handle) -> i32,
    latent_short: unsafe extern "C" fn(*const RawLatentShort, Handle) -> i32,
    eight_seek_mixed: unsafe extern "C" fn(*const RawEightSeekMixed, Handle) -> i32,
    eight_own: unsafe extern "C" fn(*const RawEightOwn, Handle) -> i32,
    eight_share: unsafe extern "C" fn(*const RawEightShare, Handle) -> i32,
    eight_send: unsafe extern "C" fn(*const RawEightSend, Handle) -> i32,
    eight_contend: unsafe extern "C" fn(*const RawEightContend, Handle) -> i32,
    eight_best: unsafe extern "C" fn(*const RawEightBest, Handle) -> i32,
    eight_wide: unsafe extern "C" fn(*const RawEightWide, Handle) -> i32,
    eight_short: unsafe extern "C" fn(*const RawEightShort, Handle) -> i32,
    latent_clock_both: unsafe extern "C" fn(*const RawLatentClockBoth, Handle) -> i32,
    latent_compress_pair: unsafe extern "C" fn(*const RawLatentCompressPair, Handle) -> i32,
    latent_compress_single: unsafe extern "C" fn(*const RawLatentCompressSingle, Handle) -> i32,
    eight_compress_pair: unsafe extern "C" fn(*const RawEightCompressPair, Handle) -> i32,
    eight_compress_single: unsafe extern "C" fn(*const RawEightCompressSingle, Handle) -> i32,
    latent_prompt8: unsafe extern "C" fn(*const RawLatentPrompt8, Handle) -> i32,
    latent_prompt5: unsafe extern "C" fn(*const RawLatentPrompt5, Handle) -> i32,
    indexed_project: unsafe extern "C" fn(*const RawIndexedProject, Handle) -> i32,
    indexed_part: unsafe extern "C" fn(*const RawIndexedPart, Handle) -> i32,
    qwen_heads: unsafe extern "C" fn(*const RawQwenHeads, Handle) -> i32,
    qwen_heads_one: unsafe extern "C" fn(*const RawQwenHeadsOne, Handle) -> i32,
    qwen_heads_twelve_one: unsafe extern "C" fn(*const RawQwenHeadsTwelveOne, Handle) -> i32,
    qwen_heads_wide_one: unsafe extern "C" fn(*const RawQwenHeadsWideOne, Handle) -> i32,
    qwen_heads_wide_twelve_one: unsafe extern "C" fn(*const RawQwenHeadsWideTwelveOne, Handle) -> i32,
    latent_prompt_split: unsafe extern "C" fn(*const RawLatentPromptSplit, Handle) -> i32,
    latent_prompt_read: unsafe extern "C" fn(*const RawLatentPromptRead, Handle) -> i32,
    latent_prompt_hot: unsafe extern "C" fn(*const RawLatentPromptHot, Handle) -> i32,
    latent_prompt_keys: unsafe extern "C" fn(*const RawLatentPromptKeys, Handle) -> i32,
    latent_prompt_place: unsafe extern "C" fn(*const RawLatentPromptPlace, Handle) -> i32,
    latent_prompt_spread: unsafe extern "C" fn(*const RawLatentPromptSpread, Handle) -> i32,
    latent_prompt_scatter: unsafe extern "C" fn(*const RawLatentPromptScatter, Handle) -> i32,
    latent_prompt_meet: unsafe extern "C" fn(*const RawLatentPromptMeet, Handle) -> i32,
    latent_prompt_product: unsafe extern "C" fn(*const RawLatentPromptProduct, Handle) -> i32,
    latent_prompt_output: unsafe extern "C" fn(*const RawLatentPromptOutput, Handle) -> i32,
    latent_prompt_down: unsafe extern "C" fn(*const RawLatentPromptDown, Handle) -> i32,
    latent_prompt_expand: unsafe extern "C" fn(*const RawLatentPromptExpand, Handle) -> i32,
    latent_prompt_push: unsafe extern "C" fn(*const RawLatentPromptPush, Handle) -> i32,
    latent_prompt_take: unsafe extern "C" fn(*const RawLatentPromptTake, Handle) -> i32,
    latent_prompt_queries: unsafe extern "C" fn(*const RawLatentPromptQueries, Handle) -> i32,
    latent_prompt_weights: unsafe extern "C" fn(*const RawLatentPromptWeights, Handle) -> i32,
    latent_prompt_clock: unsafe extern "C" fn(*const RawLatentPromptClock, Handle) -> i32,
    qwen_long_index: unsafe extern "C" fn(*const RawQwenLongIndex, Handle) -> i32,
    qwen_long_inner: unsafe extern "C" fn(*const RawQwenLongInner, Handle) -> i32,
    qwen_long_index_one: unsafe extern "C" fn(*const RawQwenLongIndexOne, Handle) -> i32,
    ink_table: unsafe extern "C" fn(*const RawInkTable, Handle) -> i32,
    ink_local: unsafe extern "C" fn(*const RawInkLocal, Handle) -> i32,
    ink_global: unsafe extern "C" fn(*const RawInkGlobal, Handle) -> i32,
    round_eight: unsafe extern "C" fn(*const RawRoundEight, Handle) -> i32,
    rounds_eight: unsafe extern "C" fn(*const RawRoundsEight, Handle) -> i32,
    keep_eight: unsafe extern "C" fn(*const RawKeepEight, Handle) -> i32,
    prompt_eight: unsafe extern "C" fn(*const RawPromptEight, Handle) -> i32,
}

impl Attention {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "attention")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("attention", library.entry::<unsafe extern "C" fn() -> u64>("attention_doors")?(), 0xdc707fa1f3fd6206)?;
            Ok(Self {
                why: library.entry("attention_why")?,
                ready: library.entry("attention_open")?,
                round_window: library.entry("attention_round_window")?,
                round_all: library.entry("attention_round_all")?,
                rounds_window: library.entry("attention_rounds_window")?,
                rounds_all: library.entry("attention_rounds_all")?,
                keep_window: library.entry("attention_keep_window")?,
                keep_all: library.entry("attention_keep_all")?,
                prompt_window: library.entry("attention_prompt_window")?,
                prompt_all: library.entry("attention_prompt_all")?,
                indexed: library.entry("attention_indexed")?,
                index_keys: library.entry("attention_index_keys")?,
                nano_read: library.entry("attention_nano_read")?,
                nano_read_raw: library.entry("attention_nano_read_raw")?,
                nano_read_tp: library.entry("attention_nano_read_tp")?,
                nano_read_rank: library.entry("attention_nano_read_rank")?,
                nano_read_long: library.entry("attention_nano_read_long")?,
                nano_pass: library.entry("attention_nano_pass")?,
                nano_pass_asks: library.entry("attention_nano_pass_asks")?,
                sparse_mqa: library.entry("attention_sparse_mqa")?,
                latent_ask: library.entry("attention_latent_ask")?,
                latent_round_ask: library.entry("attention_latent_round_ask")?,
                latent_prompt_ask: library.entry("attention_latent_prompt_ask")?,
                latent_split: library.entry("attention_latent_split")?,
                latent_query: library.entry("attention_latent_query")?,
                latent_queries: library.entry("attention_latent_queries")?,
                latent_groups: library.entry("attention_latent_groups")?,
                latent_back: library.entry("attention_latent_back")?,
                latent_engram: library.entry("attention_latent_engram")?,
                eight_split: library.entry("attention_eight_split")?,
                eight_solo: library.entry("attention_eight_solo")?,
                eight_query: library.entry("attention_eight_query")?,
                eight_groups: library.entry("attention_eight_groups")?,
                eight_back: library.entry("attention_eight_back")?,
                eight_engram: library.entry("attention_eight_engram")?,
                latent_pair: library.entry("attention_latent_pair")?,
                latent_single: library.entry("attention_latent_single")?,
                latent_prompt_pair: library.entry("attention_latent_prompt_pair")?,
                latent_prompt_single: library.entry("attention_latent_prompt_single")?,
                latent_store: library.entry("attention_latent_store")?,
                latent_near: library.entry("attention_latent_near")?,
                latent_read: library.entry("attention_latent_read")?,
                latent_seek: library.entry("attention_latent_seek")?,
                latent_own: library.entry("attention_latent_own")?,
                latent_send: library.entry("attention_latent_send")?,
                latent_contend: library.entry("attention_latent_contend")?,
                latent_best: library.entry("attention_latent_best")?,
                latent_best_remap: library.entry("attention_latent_best_remap")?,
                latent_wide: library.entry("attention_latent_wide")?,
                latent_norm128: library.entry("attention_latent_norm128")?,
                latent_norm512: library.entry("attention_latent_norm512")?,
                latent_norm1280: library.entry("attention_latent_norm1280")?,
                latent_window: library.entry("attention_latent_window")?,
                latent_few: library.entry("attention_latent_few")?,
                latent_scores: library.entry("attention_latent_scores")?,
                latent_values: library.entry("attention_latent_values")?,
                latent_publish: library.entry("attention_latent_publish")?,
                latent_clear: library.entry("attention_latent_clear")?,
                latent_high: library.entry("attention_latent_high")?,
                latent_low: library.entry("attention_latent_low")?,
                latent_counts: library.entry("attention_latent_counts")?,
                latent_pick: library.entry("attention_latent_pick")?,
                latent_pack: library.entry("attention_latent_pack")?,
                latent_place: library.entry("attention_latent_place")?,
                latent_push: library.entry("attention_latent_push")?,
                latent_take: library.entry("attention_latent_take")?,
                latent_long: library.entry("attention_latent_long")?,
                latent_cut: library.entry("attention_latent_cut")?,
                latent_blocks: library.entry("attention_latent_blocks")?,
                latent_refine: library.entry("attention_latent_refine")?,
                latent_fp8: library.entry("attention_latent_fp8")?,
                latent_window32: library.entry("attention_latent_window32")?,
                latent_values32: library.entry("attention_latent_values32")?,
                latent: library.entry("attention_latent")?,
                compress: library.entry("attention_compress")?,
                select: library.entry("attention_select")?,
                attend: library.entry("attention_attend")?,
                latent_frame: library.entry("attention_latent_frame")?,
                latent_scan: library.entry("attention_latent_scan")?,
                latent_sum: library.entry("attention_latent_sum")?,
                latent_post: library.entry("attention_latent_post")?,
                latent_remap: library.entry("attention_latent_remap")?,
                latent_mixed: library.entry("attention_latent_mixed")?,
                eight_mixed: library.entry("attention_eight_mixed")?,
                eight_near: library.entry("attention_eight_near")?,
                latent_attend: library.entry("attention_latent_attend")?,
                latent_raw: library.entry("attention_latent_raw")?,
                latent_clock: library.entry("attention_latent_clock")?,
                eight_clock: library.entry("attention_eight_clock")?,
                latent_finish: library.entry("attention_latent_finish")?,
                latent_solo: library.entry("attention_latent_solo")?,
                latent_reset: library.entry("attention_latent_reset")?,
                latent_append: library.entry("attention_latent_append")?,
                latent_seek_mixed: library.entry("attention_latent_seek_mixed")?,
                latent_index_clock: library.entry("attention_latent_index_clock")?,
                eight_index_ask: library.entry("attention_eight_index_ask")?,
                latent_share: library.entry("attention_latent_share")?,
                latent_short: library.entry("attention_latent_short")?,
                eight_seek_mixed: library.entry("attention_eight_seek_mixed")?,
                eight_own: library.entry("attention_eight_own")?,
                eight_share: library.entry("attention_eight_share")?,
                eight_send: library.entry("attention_eight_send")?,
                eight_contend: library.entry("attention_eight_contend")?,
                eight_best: library.entry("attention_eight_best")?,
                eight_wide: library.entry("attention_eight_wide")?,
                eight_short: library.entry("attention_eight_short")?,
                latent_clock_both: library.entry("attention_latent_clock_both")?,
                latent_compress_pair: library.entry("attention_latent_compress_pair")?,
                latent_compress_single: library.entry("attention_latent_compress_single")?,
                eight_compress_pair: library.entry("attention_eight_compress_pair")?,
                eight_compress_single: library.entry("attention_eight_compress_single")?,
                latent_prompt8: library.entry("attention_latent_prompt8")?,
                latent_prompt5: library.entry("attention_latent_prompt5")?,
                indexed_project: library.entry("attention_indexed_project")?,
                indexed_part: library.entry("attention_indexed_part")?,
                qwen_heads: library.entry("attention_qwen_heads")?,
                qwen_heads_one: library.entry("attention_qwen_heads_one")?,
                qwen_heads_twelve_one: library.entry("attention_qwen_heads_twelve_one")?,
                qwen_heads_wide_one: library.entry("attention_qwen_heads_wide_one")?,
                qwen_heads_wide_twelve_one: library.entry("attention_qwen_heads_wide_twelve_one")?,
                latent_prompt_split: library.entry("attention_latent_prompt_split")?,
                latent_prompt_read: library.entry("attention_latent_prompt_read")?,
                latent_prompt_hot: library.entry("attention_latent_prompt_hot")?,
                latent_prompt_keys: library.entry("attention_latent_prompt_keys")?,
                latent_prompt_place: library.entry("attention_latent_prompt_place")?,
                latent_prompt_spread: library.entry("attention_latent_prompt_spread")?,
                latent_prompt_scatter: library.entry("attention_latent_prompt_scatter")?,
                latent_prompt_meet: library.entry("attention_latent_prompt_meet")?,
                latent_prompt_product: library.entry("attention_latent_prompt_product")?,
                latent_prompt_output: library.entry("attention_latent_prompt_output")?,
                latent_prompt_down: library.entry("attention_latent_prompt_down")?,
                latent_prompt_expand: library.entry("attention_latent_prompt_expand")?,
                latent_prompt_push: library.entry("attention_latent_prompt_push")?,
                latent_prompt_take: library.entry("attention_latent_prompt_take")?,
                latent_prompt_queries: library.entry("attention_latent_prompt_queries")?,
                latent_prompt_weights: library.entry("attention_latent_prompt_weights")?,
                latent_prompt_clock: library.entry("attention_latent_prompt_clock")?,
                qwen_long_index: library.entry("attention_qwen_long_index")?,
                qwen_long_inner: library.entry("attention_qwen_long_inner")?,
                qwen_long_index_one: library.entry("attention_qwen_long_index_one")?,
                ink_table: library.entry("attention_ink_table")?,
                ink_local: library.entry("attention_ink_local")?,
                ink_global: library.entry("attention_ink_global")?,
                round_eight: library.entry("attention_round_eight")?,
                rounds_eight: library.entry("attention_rounds_eight")?,
                keep_eight: library.entry("attention_keep_eight")?,
                prompt_eight: library.entry("attention_prompt_eight")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("attention_open", (self.ready)(queue), self.why) }
    }
}

/// One chat, 1 to 8 rows: norm and RoPE of Q and K, K and V to their slots, attention over the last 2,048 rows, gate. One program
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundWindow {
    /// 1..=8
    pub rows: i32,
    /// 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two
    pub heads: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848. rows that keys and values have room for
    pub slots: i32,
    /// 1..=8388608. entries of the page table
    pub pages: i32,
    /// 1..=134217728. positions that angles has
    pub reach: i32,
    pub eps: f32,
    /// of the scores, before the softmax
    pub scale: f32,
    /// read: i32 [1], at a multiple of 4. rows of the chat, those of this round among them
    pub length: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub positions: Spot,
    /// read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept
    pub places: Spot,
    /// read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values
    pub table: Spot,
    /// read: i32 [rows], at a multiple of 4. bits 0 to 7: the rows of this round that a row sees, itself among them; from bit 8 on: how many of the round stand before it. A chain: (2 << r) - 1 + (r << 8)
    pub family: Spot,
    /// read: f32 [reach][128], at a multiple of 16. 64 cosines, 64 sines
    pub angles: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [rows][heads][128], at a multiple of 16. normed and turned where it lies
    pub q: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [rows][85760], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawRoundWindow {
    rows: i32,
    heads: i32,
    kv_heads: i32,
    slots: i32,
    pages: i32,
    reach: i32,
    eps: f32,
    scale: f32,
    length: u64,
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
}
const _: () = assert!(size_of::<RawRoundWindow>() == 144 && std::mem::offset_of!(RawRoundWindow, output) == 136);

impl RoundWindow {
    pub const NAME: &'static str = "attention_round_window";

    /// So many bytes `length` has; none if the numbers make no size.
    pub fn length_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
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
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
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
    pub fn k_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(85760)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("heads", &[self.heads], 8..=32)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        range("reach", &[self.reach], 1..=134217728)?;
        self.length.takes("length", Self::length_bytes(), 4)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.family.takes("family", Self::family_bytes(self.rows), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.reach), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_heads), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_heads), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "length", self.length.first(Self::length_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.pages))),
            (Use::In, "family", self.family.first(Self::family_bytes(self.rows))),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.reach))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads))),
            (Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.kv_heads))),
            (Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.kv_heads))),
            (Use::InOut, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRoundWindow> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRoundWindow {
            rows: self.rows,
            heads: self.heads,
            kv_heads: self.kv_heads,
            slots: self.slots,
            pages: self.pages,
            reach: self.reach,
            eps: self.eps,
            scale: self.scale,
            length: ground.address(self.length)?,
            positions: ground.address(self.positions)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            family: ground.address(self.family)?,
            angles: ground.address(self.angles)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            q: ground.address(self.q)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.round_window)(&raw, queue) }, of.why)
    }
}

/// One chat, 1 to 8 rows: norm of Q and K, K and V to their slots, attention over the whole chat, gate. One program
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundAll {
    /// 1..=8
    pub rows: i32,
    /// 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two
    pub heads: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848. rows that keys and values have room for
    pub slots: i32,
    /// 1..=8388608. entries of the page table
    pub pages: i32,
    pub eps: f32,
    /// of the scores, before the softmax
    pub scale: f32,
    /// read: i32 [1], at a multiple of 4. rows of the chat, those of this round among them
    pub length: Spot,
    /// read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept
    pub places: Spot,
    /// read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values
    pub table: Spot,
    /// read: i32 [rows], at a multiple of 4. as in round_window
    pub family: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [rows][heads][128], at a multiple of 16. normed where it lies
    pub q: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [rows][85760], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawRoundAll {
    rows: i32,
    heads: i32,
    kv_heads: i32,
    slots: i32,
    pages: i32,
    eps: f32,
    scale: f32,
    length: u64,
    places: u64,
    table: u64,
    family: u64,
    gate: u64,
    k: u64,
    v: u64,
    q: u64,
    keys: u64,
    values: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawRoundAll>() == 128 && std::mem::offset_of!(RawRoundAll, output) == 120);

impl RoundAll {
    pub const NAME: &'static str = "attention_round_all";

    /// So many bytes `length` has; none if the numbers make no size.
    pub fn length_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `family` has; none if the numbers make no size.
    pub fn family_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(85760)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("heads", &[self.heads], 8..=32)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        self.length.takes("length", Self::length_bytes(), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.family.takes("family", Self::family_bytes(self.rows), 4)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_heads), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_heads), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "length", self.length.first(Self::length_bytes())),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.pages))),
            (Use::In, "family", self.family.first(Self::family_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads))),
            (Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.kv_heads))),
            (Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.kv_heads))),
            (Use::InOut, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRoundAll> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRoundAll {
            rows: self.rows,
            heads: self.heads,
            kv_heads: self.kv_heads,
            slots: self.slots,
            pages: self.pages,
            eps: self.eps,
            scale: self.scale,
            length: ground.address(self.length)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            family: ground.address(self.family)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            q: ground.address(self.q)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.round_all)(&raw, queue) }, of.why)
    }
}

/// Rounds of several chats, 1 to 8 rows of each: what round_window does for one, with the same bits for every row. Three programs
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundsWindow {
    /// 1..=64. of all chats together
    pub rows: i32,
    /// 1..=64. entries: a chat with 1 to 8 of its rows, or with none
    pub chats: i32,
    /// 1..=256. lines of the page tables
    pub tables: i32,
    /// 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two
    pub heads: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=8388608. entries of each chat's page table
    pub pages: i32,
    /// 1..=134217728. positions that angles has
    pub reach: i32,
    pub eps: f32,
    pub scale: f32,
    /// read: i32 [chats + 1], at a multiple of 4. a chat's first row in this round, no more than 8 before the next chat's; the last number is `rows`
    pub starts: Spot,
    /// read: i32 [chats], at a multiple of 4. rows of each entry's chat up to its last row here
    pub length: Spot,
    /// read: i32 [chats], at a multiple of 4. each entry's line in `table`
    pub whose: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub positions: Spot,
    /// read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept
    pub places: Spot,
    /// read: i32 [tables][pages], at a multiple of 4. page of the chat -> page of keys and values
    pub table: Spot,
    /// read: i32 [rows], at a multiple of 4. as in round_window; bit 0 is the chat's first row
    pub family: Spot,
    /// read: f32 [reach][128], at a multiple of 16
    pub angles: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [rows][heads][128], at a multiple of 16
    pub q: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [rows][85760], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawRoundsWindow {
    rows: i32,
    chats: i32,
    tables: i32,
    heads: i32,
    kv_heads: i32,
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
}
const _: () = assert!(size_of::<RawRoundsWindow>() == 168 && std::mem::offset_of!(RawRoundsWindow, output) == 160);

impl RoundsWindow {
    pub const NAME: &'static str = "attention_rounds_window";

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
    pub fn k_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(85760)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("chats", &[self.chats], 1..=64)?;
        range("tables", &[self.tables], 1..=256)?;
        range("heads", &[self.heads], 8..=32)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        range("reach", &[self.reach], 1..=134217728)?;
        self.starts.takes("starts", Self::starts_bytes(self.chats), 4)?;
        self.length.takes("length", Self::length_bytes(self.chats), 4)?;
        self.whose.takes("whose", Self::whose_bytes(self.chats), 4)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.tables, self.pages), 4)?;
        self.family.takes("family", Self::family_bytes(self.rows), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.reach), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_heads), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_heads), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "starts", self.starts.first(Self::starts_bytes(self.chats))),
            (Use::In, "length", self.length.first(Self::length_bytes(self.chats))),
            (Use::In, "whose", self.whose.first(Self::whose_bytes(self.chats))),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.tables, self.pages))),
            (Use::In, "family", self.family.first(Self::family_bytes(self.rows))),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.reach))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads))),
            (Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.kv_heads))),
            (Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.kv_heads))),
            (Use::InOut, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRoundsWindow> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRoundsWindow {
            rows: self.rows,
            chats: self.chats,
            tables: self.tables,
            heads: self.heads,
            kv_heads: self.kv_heads,
            slots: self.slots,
            pages: self.pages,
            reach: self.reach,
            eps: self.eps,
            scale: self.scale,
            starts: ground.address(self.starts)?,
            length: ground.address(self.length)?,
            whose: ground.address(self.whose)?,
            positions: ground.address(self.positions)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            family: ground.address(self.family)?,
            angles: ground.address(self.angles)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            q: ground.address(self.q)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.rounds_window)(&raw, queue) }, of.why)
    }
}

/// Rounds of several chats, 1 to 8 rows of each: what round_all does for one, with the same bits for every row. Three programs
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundsAll {
    /// 1..=64. of all chats together
    pub rows: i32,
    /// 1..=64. entries: a chat with 1 to 8 of its rows, or with none
    pub chats: i32,
    /// 1..=256. lines of the page tables
    pub tables: i32,
    /// 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two
    pub heads: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=8388608. entries of each chat's page table
    pub pages: i32,
    pub eps: f32,
    pub scale: f32,
    /// read: i32 [chats + 1], at a multiple of 4. a chat's first row in this round, no more than 8 before the next chat's; the last number is `rows`
    pub starts: Spot,
    /// read: i32 [chats], at a multiple of 4. rows of each entry's chat up to its last row here
    pub length: Spot,
    /// read: i32 [chats], at a multiple of 4. each entry's line in `table`
    pub whose: Spot,
    /// read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept
    pub places: Spot,
    /// read: i32 [tables][pages], at a multiple of 4. page of the chat -> page of keys and values
    pub table: Spot,
    /// read: i32 [rows], at a multiple of 4. as in round_window; bit 0 is the chat's first row
    pub family: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [rows][heads][128], at a multiple of 16
    pub q: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [rows][85760], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawRoundsAll {
    rows: i32,
    chats: i32,
    tables: i32,
    heads: i32,
    kv_heads: i32,
    slots: i32,
    pages: i32,
    eps: f32,
    scale: f32,
    starts: u64,
    length: u64,
    whose: u64,
    places: u64,
    table: u64,
    family: u64,
    gate: u64,
    k: u64,
    v: u64,
    q: u64,
    keys: u64,
    values: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawRoundsAll>() == 152 && std::mem::offset_of!(RawRoundsAll, output) == 144);

impl RoundsAll {
    pub const NAME: &'static str = "attention_rounds_all";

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

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(85760)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("chats", &[self.chats], 1..=64)?;
        range("tables", &[self.tables], 1..=256)?;
        range("heads", &[self.heads], 8..=32)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        self.starts.takes("starts", Self::starts_bytes(self.chats), 4)?;
        self.length.takes("length", Self::length_bytes(self.chats), 4)?;
        self.whose.takes("whose", Self::whose_bytes(self.chats), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.tables, self.pages), 4)?;
        self.family.takes("family", Self::family_bytes(self.rows), 4)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_heads), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_heads), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "starts", self.starts.first(Self::starts_bytes(self.chats))),
            (Use::In, "length", self.length.first(Self::length_bytes(self.chats))),
            (Use::In, "whose", self.whose.first(Self::whose_bytes(self.chats))),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.tables, self.pages))),
            (Use::In, "family", self.family.first(Self::family_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads))),
            (Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.kv_heads))),
            (Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.kv_heads))),
            (Use::InOut, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRoundsAll> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRoundsAll {
            rows: self.rows,
            chats: self.chats,
            tables: self.tables,
            heads: self.heads,
            kv_heads: self.kv_heads,
            slots: self.slots,
            pages: self.pages,
            eps: self.eps,
            scale: self.scale,
            starts: ground.address(self.starts)?,
            length: ground.address(self.length)?,
            whose: ground.address(self.whose)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            family: ground.address(self.family)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            q: ground.address(self.q)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.rounds_all)(&raw, queue) }, of.why)
    }
}

/// K and V of many rows to their slots, K normed and turned
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeepWindow {
    /// 1..=16384
    pub rows: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=134217728. positions that angles has
    pub reach: i32,
    pub eps: f32,
    /// read: i32 [rows], at a multiple of 4
    pub positions: Spot,
    /// read: i32 [rows], at a multiple of 4. the slot of each row; -1: it is not kept
    pub places: Spot,
    /// read: f32 [reach][128], at a multiple of 16. 64 cosines, 64 sines
    pub angles: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub values: Spot,
}

#[repr(C)]
pub(crate) struct RawKeepWindow {
    rows: i32,
    kv_heads: i32,
    slots: i32,
    reach: i32,
    eps: f32,
    positions: u64,
    places: u64,
    angles: u64,
    k: u64,
    v: u64,
    keys: u64,
    values: u64,
}
const _: () = assert!(size_of::<RawKeepWindow>() == 80 && std::mem::offset_of!(RawKeepWindow, values) == 72);

impl KeepWindow {
    pub const NAME: &'static str = "attention_keep_window";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(reach: i32) -> Option<u64> {
        bytes(32, &[whole(reach), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("reach", &[self.reach], 1..=134217728)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.reach), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_heads), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.reach))),
            (Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.kv_heads))),
            (Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.kv_heads))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawKeepWindow> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawKeepWindow {
            rows: self.rows,
            kv_heads: self.kv_heads,
            slots: self.slots,
            reach: self.reach,
            eps: self.eps,
            positions: ground.address(self.positions)?,
            places: ground.address(self.places)?,
            angles: ground.address(self.angles)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.keep_window)(&raw, queue) }, of.why)
    }
}

/// K and V of many rows to their slots, K normed
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeepAll {
    /// 1..=16384
    pub rows: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848
    pub slots: i32,
    pub eps: f32,
    /// read: i32 [rows], at a multiple of 4. the slot of each row; -1: it is not kept
    pub places: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][kv_heads][128], at a multiple of 16
    pub values: Spot,
}

#[repr(C)]
pub(crate) struct RawKeepAll {
    rows: i32,
    kv_heads: i32,
    slots: i32,
    eps: f32,
    places: u64,
    k: u64,
    v: u64,
    keys: u64,
    values: u64,
}
const _: () = assert!(size_of::<RawKeepAll>() == 56 && std::mem::offset_of!(RawKeepAll, values) == 48);

impl KeepAll {
    pub const NAME: &'static str = "attention_keep_all";

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_heads), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.kv_heads))),
            (Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.kv_heads))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawKeepAll> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawKeepAll {
            rows: self.rows,
            kv_heads: self.kv_heads,
            slots: self.slots,
            eps: self.eps,
            places: ground.address(self.places)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.keep_all)(&raw, queue) }, of.why)
    }
}

/// The last rows of one chat: norm and RoPE of Q, attention over the 2,048 rows up to each, gate
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptWindow {
    /// 1..=16384
    pub rows: i32,
    /// 8..=32. of Q: 8 or 16 for each head of K and V
    pub heads: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=8388608. entries of the page table
    pub pages: i32,
    /// 1..=134217728. positions that angles has
    pub reach: i32,
    /// 1..=134217728. rows that the chat has, as far as is known: only the time hangs on it
    pub expected: i32,
    pub eps: f32,
    /// of the scores, before the softmax
    pub scale: f32,
    /// read: i32 [1], at a multiple of 4. rows of the chat, those of this pass among them
    pub length: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub positions: Spot,
    /// read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values
    pub table: Spot,
    /// read: f32 [reach][128], at a multiple of 16
    pub angles: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub q: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [slots][kv_heads][128], at a multiple of 16
    pub keys: Spot,
    /// read: half [slots][kv_heads][128], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [320][16640], at a multiple of 16. 21 MB, however many rows
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawPromptWindow {
    rows: i32,
    heads: i32,
    kv_heads: i32,
    slots: i32,
    pages: i32,
    reach: i32,
    expected: i32,
    eps: f32,
    scale: f32,
    length: u64,
    positions: u64,
    table: u64,
    angles: u64,
    q: u64,
    gate: u64,
    keys: u64,
    values: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawPromptWindow>() == 120 && std::mem::offset_of!(RawPromptWindow, output) == 112);

impl PromptWindow {
    pub const NAME: &'static str = "attention_prompt_window";

    /// So many bytes `length` has; none if the numbers make no size.
    pub fn length_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(reach: i32) -> Option<u64> {
        bytes(32, &[whole(reach), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(320), whole(16640)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("heads", &[self.heads], 8..=32)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        range("reach", &[self.reach], 1..=134217728)?;
        range("expected", &[self.expected], 1..=134217728)?;
        self.length.takes("length", Self::length_bytes(), 4)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.reach), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "length", self.length.first(Self::length_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.pages))),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.reach))),
            (Use::In, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads))),
            (Use::In, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::In, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPromptWindow> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPromptWindow {
            rows: self.rows,
            heads: self.heads,
            kv_heads: self.kv_heads,
            slots: self.slots,
            pages: self.pages,
            reach: self.reach,
            expected: self.expected,
            eps: self.eps,
            scale: self.scale,
            length: ground.address(self.length)?,
            positions: ground.address(self.positions)?,
            table: ground.address(self.table)?,
            angles: ground.address(self.angles)?,
            q: ground.address(self.q)?,
            gate: ground.address(self.gate)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.prompt_window)(&raw, queue) }, of.why)
    }
}

/// The last rows of one chat: norm of Q, attention over all rows up to each, gate
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptAll {
    /// 1..=16384
    pub rows: i32,
    /// 8..=32. of Q: 8 or 16 for each head of K and V
    pub heads: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=8388608
    pub pages: i32,
    /// 1..=134217728. rows that the chat has, as far as is known: only the time hangs on it
    pub expected: i32,
    pub eps: f32,
    pub scale: f32,
    /// read: i32 [1], at a multiple of 4. rows of the chat, those of this pass among them
    pub length: Spot,
    /// read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values
    pub table: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub q: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [slots][kv_heads][128], at a multiple of 16
    pub keys: Spot,
    /// read: half [slots][kv_heads][128], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [320][16640], at a multiple of 16. 21 MB, however many rows
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawPromptAll {
    rows: i32,
    heads: i32,
    kv_heads: i32,
    slots: i32,
    pages: i32,
    expected: i32,
    eps: f32,
    scale: f32,
    length: u64,
    table: u64,
    q: u64,
    gate: u64,
    keys: u64,
    values: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawPromptAll>() == 96 && std::mem::offset_of!(RawPromptAll, output) == 88);

impl PromptAll {
    pub const NAME: &'static str = "attention_prompt_all";

    /// So many bytes `length` has; none if the numbers make no size.
    pub fn length_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(kv_heads), whole(128)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(320), whole(16640)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("heads", &[self.heads], 8..=32)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        range("expected", &[self.expected], 1..=134217728)?;
        self.length.takes("length", Self::length_bytes(), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "length", self.length.first(Self::length_bytes())),
            (Use::In, "table", self.table.first(Self::table_bytes(self.pages))),
            (Use::In, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads))),
            (Use::In, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::In, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPromptAll> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPromptAll {
            rows: self.rows,
            heads: self.heads,
            kv_heads: self.kv_heads,
            slots: self.slots,
            pages: self.pages,
            expected: self.expected,
            eps: self.eps,
            scale: self.scale,
            length: ground.address(self.length)?,
            table: ground.address(self.table)?,
            q: ground.address(self.q)?,
            gate: ground.address(self.gate)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.prompt_all)(&raw, queue) }, of.why)
    }
}

/// Causal QSA on 16-row physical pages and four-row logical groups
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Indexed {
    /// 1..=4096
    pub rows: i32,
    /// 1..=8. rows at up to 8, one final boundary for longer reads
    pub keep: i32,
    /// 1..=65536. entries in logical page table
    pub pages: i32,
    /// 16..=1048576. physical rows, multiple of 16
    pub slots: i32,
    /// read: i32 [1], at a multiple of 4. absolute position of row 0
    pub first: Spot,
    /// read: i32 [rows], at a multiple of 4. physical row, -1 read only, -2 warmup (zero outputs, no cache access)
    pub places: Spot,
    /// read: i32 [pages], at a multiple of 4. position p -> table[p/16]*16+p%16
    pub table: Spot,
    /// read: half [rows][9856], at a multiple of 16. 16*(Q256,gate256), K512, V512, index Q512, index K128
    pub projected: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: f32 [rows][2][64], at a multiple of 4. row then group start, each cos[32],sin[32]
    pub angles: Spot,
    /// read: half [3][128], at a multiple of 16. first (first % 4) raw index keys, zero rest
    pub past: Spot,
    /// written: half [keep][3][128], at a multiple of 16. update per row, reset on complete group
    pub history: Spot,
    /// read and written: half [slots][2][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][2][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [slots / 4][128], at a multiple of 16. write only on completion, physical row / 4
    pub index: Spot,
    /// work space: f32 [rows][slots / 4], at a multiple of 4
    pub scores: Spot,
    /// work space: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
    /// work space: f32 [rows][4608], at a multiple of 4. normalized Q and index queries
    pub sums: Spot,
    /// written: half [rows][16][256], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawIndexed {
    rows: i32,
    keep: i32,
    pages: i32,
    slots: i32,
    first: u64,
    places: u64,
    table: u64,
    projected: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    angles: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    scores: u64,
    chosen: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawIndexed>() == 160 && std::mem::offset_of!(RawIndexed, output) == 152);

impl Indexed {
    pub const NAME: &'static str = "attention_indexed";

    /// So many bytes `first` has; none if the numbers make no size.
    pub fn first_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(9856)])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2), whole(64)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(2), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(2), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[over(whole(slots), whole(4)), whole(128)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, slots: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(whole(slots), whole(4))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4608)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("keep", &[self.keep], 1..=8)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        self.first.takes("first", Self::first_bytes(), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots), 16)?;
        self.index.takes("index", Self::index_bytes(self.slots), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.slots), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "first", self.first.first(Self::first_bytes())),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.pages))),
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows))),
            (Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes())),
            (Use::In, "knorm", self.knorm.first(Self::knorm_bytes())),
            (Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes())),
            (Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::In, "past", self.past.first(Self::past_bytes())),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots))),
            (Use::InOut, "index", self.index.first(Self::index_bytes(self.slots))),
            (Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows, self.slots))),
            (Use::Work, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawIndexed> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawIndexed {
            rows: self.rows,
            keep: self.keep,
            pages: self.pages,
            slots: self.slots,
            first: ground.address(self.first)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            projected: ground.address(self.projected)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            angles: ground.address(self.angles)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            scores: ground.address(self.scores)?,
            chosen: ground.address(self.chosen)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.indexed)(&raw, queue) }, of.why)
    }
}

/// Write paged MQA and index keys and prepare the index queries
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexKeys {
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
    /// read and written: half [slots][640], at a multiple of 16. K256 V256 normalized index K128
    pub cache: Spot,
}

#[repr(C)]
pub(crate) struct RawIndexKeys {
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
const _: () = assert!(size_of::<RawIndexKeys>() == 88 && std::mem::offset_of!(RawIndexKeys, cache) == 80);

impl IndexKeys {
    pub const NAME: &'static str = "attention_index_keys";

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
        bytes(16, &[whole(slots), whole(640)])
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
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawIndexKeys> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawIndexKeys {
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

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.index_keys)(&raw, queue) }, of.why)
    }
}

/// Nano TP4 prompt index and paired attention on replicated FP16 pages
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoRead {
    /// 65..=4096
    pub rows: i32,
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// 1..=24
    pub chats: i32,
    /// read: i32 [rows][2], at a multiple of 4
    pub where_at: Spot,
    /// read: i32 [chats][pages], at a multiple of 4
    pub table: Spot,
    /// read: half [rows][4][256], at a multiple of 16
    pub q: Spot,
    /// read: half [rows][4][128], at a multiple of 16
    pub iq: Spot,
    /// read: half [rows][132], at a multiple of 16
    pub raw: Spot,
    /// read: half [slots][640], at a multiple of 16
    pub cache: Spot,
    /// work space: i32 [rows][2048], at a multiple of 4
    pub picked: Spot,
    /// work space: f32 [rows][2048], at a multiple of 4
    pub scores: Spot,
    /// work space: i32 [rows][5120], at a multiple of 4. score workspace then packed physical positions and row masks
    pub scratch: Spot,
    /// written: half [rows][4][256], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoRead {
    rows: i32,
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
    scratch: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoRead>() == 96 && std::mem::offset_of!(RawNanoRead, output) == 88);

impl NanoRead {
    pub const NAME: &'static str = "attention_nano_read";

    /// So many bytes `where_at` has; none if the numbers make no size.
    pub fn where_at_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(chats: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(pages)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4), whole(256)])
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
        bytes(16, &[whole(slots), whole(640)])
    }

    /// So many bytes `picked` has; none if the numbers make no size.
    pub fn picked_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(5120)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4), whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 65..=4096)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        range("chats", &[self.chats], 1..=24)?;
        self.where_at.takes("where_at", Self::where_at_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.chats, self.pages), 4)?;
        self.q.takes("q", Self::q_bytes(self.rows), 16)?;
        self.iq.takes("iq", Self::iq_bytes(self.rows), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.rows), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        self.picked.takes("picked", Self::picked_bytes(self.rows), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "where_at", self.where_at.first(Self::where_at_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.chats, self.pages))),
            (Use::In, "q", self.q.first(Self::q_bytes(self.rows))),
            (Use::In, "iq", self.iq.first(Self::iq_bytes(self.rows))),
            (Use::In, "raw", self.raw.first(Self::raw_bytes(self.rows))),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::Work, "picked", self.picked.first(Self::picked_bytes(self.rows))),
            (Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoRead {
            rows: self.rows,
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
            scratch: ground.address(self.scratch)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read)(&raw, queue) }, of.why)
    }
}

/// TP4 prompt index keys and weights, projected by row and gathered
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadRaw {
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
    /// 65..=4096
    pub rows: i32,
    /// read: half [rows][3072], at a multiple of 16
    pub input: Spot,
    /// read: half [132][3072], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][132], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadRaw {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadRaw>() == 80 && std::mem::offset_of!(RawNanoReadRaw, output) == 72);

impl NanoReadRaw {
    pub const NAME: &'static str = "attention_nano_read_raw";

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
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(132), whole(3072)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(132)])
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
        range("rows", &[self.rows], 65..=4096)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.cards, self.stride))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.cards, self.stride))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadRaw> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadRaw {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_raw)(&raw, queue) }, of.why)
    }
}

/// Share exact prompt index positions among the four attention ranks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadTp {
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
    /// 65..=4096
    pub rows: i32,
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// 1..=24
    pub chats: i32,
    /// read: i32 [rows][2], at a multiple of 4
    pub where_at: Spot,
    /// read: i32 [chats][pages], at a multiple of 4
    pub table: Spot,
    /// read: half [rows][4][256], at a multiple of 16
    pub q: Spot,
    /// read: half [rows][4][128], at a multiple of 16
    pub iq: Spot,
    /// read: half [rows][132], at a multiple of 16
    pub raw: Spot,
    /// read: half [slots][640], at a multiple of 16
    pub cache: Spot,
    /// work space: i32 [rows][2048], at a multiple of 4
    pub picked: Spot,
    /// work space: f32 [rows][2048], at a multiple of 4
    pub scores: Spot,
    /// work space: i32 [rows][5120], at a multiple of 4. score workspace then packed physical positions and row masks
    pub scratch: Spot,
    /// written: half [rows][4][256], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadTp {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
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
    scratch: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadTp>() == 144 && std::mem::offset_of!(RawNanoReadTp, output) == 136);

impl NanoReadTp {
    pub const NAME: &'static str = "attention_nano_read_tp";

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

    /// So many bytes `where_at` has; none if the numbers make no size.
    pub fn where_at_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(chats: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(pages)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4), whole(256)])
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
        bytes(16, &[whole(slots), whole(640)])
    }

    /// So many bytes `picked` has; none if the numbers make no size.
    pub fn picked_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(5120)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4), whole(256)])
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
        range("rows", &[self.rows], 65..=4096)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        range("chats", &[self.chats], 1..=24)?;
        self.where_at.takes("where_at", Self::where_at_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.chats, self.pages), 4)?;
        self.q.takes("q", Self::q_bytes(self.rows), 16)?;
        self.iq.takes("iq", Self::iq_bytes(self.rows), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.rows), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        self.picked.takes("picked", Self::picked_bytes(self.rows), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.cards, self.stride))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.cards, self.stride))),
            (Use::In, "where_at", self.where_at.first(Self::where_at_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.chats, self.pages))),
            (Use::In, "q", self.q.first(Self::q_bytes(self.rows))),
            (Use::In, "iq", self.iq.first(Self::iq_bytes(self.rows))),
            (Use::In, "raw", self.raw.first(Self::raw_bytes(self.rows))),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::Work, "picked", self.picked.first(Self::picked_bytes(self.rows))),
            (Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadTp> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadTp {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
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
            scratch: ground.address(self.scratch)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_tp)(&raw, queue) }, of.why)
    }
}

/// Exact picks for rows rank, rank + 4, ... in a Nano pass
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadRank {
    /// 0..=3
    pub rank: i32,
    /// 512..=4096
    pub rows: i32,
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// 1..=24
    pub chats: i32,
    /// read: i32 [rows][2], at a multiple of 4
    pub where_at: Spot,
    /// read: i32 [chats][pages], at a multiple of 4
    pub table: Spot,
    /// read: half [rows][4][128], at a multiple of 16
    pub iq: Spot,
    /// read: half [rows][132], at a multiple of 16
    pub raw: Spot,
    /// read: half [slots][640], at a multiple of 16
    pub cache: Spot,
    /// written: i32 [up(rows, 4) / 4][2048], at a multiple of 16
    pub picked: Spot,
    /// work space: f32 [up(rows, 4) / 4][2048], at a multiple of 4
    pub scores: Spot,
    /// work space: i32 [up(rows, 4) / 4][8192], at a multiple of 4
    pub scratch: Spot,
    /// work space: u16 [up(rows, 4) / 4][pages][16], at a multiple of 16
    pub sheet: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadRank {
    rank: i32,
    rows: i32,
    pages: i32,
    slots: i32,
    chats: i32,
    where_at: u64,
    table: u64,
    iq: u64,
    raw: u64,
    cache: u64,
    picked: u64,
    scores: u64,
    scratch: u64,
    sheet: u64,
}
const _: () = assert!(size_of::<RawNanoReadRank>() == 96 && std::mem::offset_of!(RawNanoReadRank, sheet) == 88);

impl NanoReadRank {
    pub const NAME: &'static str = "attention_nano_read_rank";

    /// So many bytes `where_at` has; none if the numbers make no size.
    pub fn where_at_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(chats: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(pages)])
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
        bytes(16, &[whole(slots), whole(640)])
    }

    /// So many bytes `picked` has; none if the numbers make no size.
    pub fn picked_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(rows), whole(4)), whole(4)), whole(2048)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(rows), whole(4)), whole(4)), whole(2048)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(rows), whole(4)), whole(4)), whole(8192)])
    }

    /// So many bytes `sheet` has; none if the numbers make no size.
    pub fn sheet_bytes(rows: i32, pages: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(pages), whole(16)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 512..=4096)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        range("chats", &[self.chats], 1..=24)?;
        self.where_at.takes("where_at", Self::where_at_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.chats, self.pages), 4)?;
        self.iq.takes("iq", Self::iq_bytes(self.rows), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.rows), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        self.picked.takes("picked", Self::picked_bytes(self.rows), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        self.sheet.takes("sheet", Self::sheet_bytes(self.rows, self.pages), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "where_at", self.where_at.first(Self::where_at_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.chats, self.pages))),
            (Use::In, "iq", self.iq.first(Self::iq_bytes(self.rows))),
            (Use::In, "raw", self.raw.first(Self::raw_bytes(self.rows))),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::Out, "picked", self.picked.first(Self::picked_bytes(self.rows))),
            (Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
            (Use::Work, "sheet", self.sheet.first(Self::sheet_bytes(self.rows, self.pages))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadRank> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadRank {
            rank: self.rank,
            rows: self.rows,
            pages: self.pages,
            slots: self.slots,
            chats: self.chats,
            where_at: ground.address(self.where_at)?,
            table: ground.address(self.table)?,
            iq: ground.address(self.iq)?,
            raw: ground.address(self.raw)?,
            cache: ground.address(self.cache)?,
            picked: ground.address(self.picked)?,
            scores: ground.address(self.scores)?,
            scratch: ground.address(self.scratch)?,
            sheet: ground.address(self.sheet)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_rank)(&raw, queue) }, of.why)
    }
}

/// Screen and send a quarter of Nano picks, gather and attend on local heads
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadLong {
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
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// 1..=24
    pub chats: i32,
    /// read: i32 [rows][2], at a multiple of 4
    pub where_at: Spot,
    /// read: i32 [chats][pages], at a multiple of 4
    pub table: Spot,
    /// read: half [rows][4][256], at a multiple of 16
    pub q: Spot,
    /// read: half [slots][640], at a multiple of 16
    pub cache: Spot,
    /// read: half [rows][4][128], at a multiple of 16
    pub iq: Spot,
    /// read: half [rows][132], at a multiple of 16
    pub raw: Spot,
    /// work space: i32 [rows][2048], at a multiple of 16
    pub picked: Spot,
    /// work space: f32 [rows][2048], at a multiple of 4
    pub scores: Spot,
    /// work space: i32 [rows][5120], at a multiple of 4
    pub scratch: Spot,
    /// work space: u16 [up(rows, 4) / 4][pages][16], at a multiple of 16
    pub sheet: Spot,
    /// written: half [rows][4][256], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadLong {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    pages: i32,
    slots: i32,
    chats: i32,
    where_at: u64,
    table: u64,
    q: u64,
    cache: u64,
    iq: u64,
    raw: u64,
    picked: u64,
    scores: u64,
    scratch: u64,
    sheet: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadLong>() == 152 && std::mem::offset_of!(RawNanoReadLong, output) == 144);

impl NanoReadLong {
    pub const NAME: &'static str = "attention_nano_read_long";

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

    /// So many bytes `where_at` has; none if the numbers make no size.
    pub fn where_at_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(chats: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(pages)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4), whole(256)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(640)])
    }

    /// So many bytes `iq` has; none if the numbers make no size.
    pub fn iq_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4), whole(128)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(132)])
    }

    /// So many bytes `picked` has; none if the numbers make no size.
    pub fn picked_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(5120)])
    }

    /// So many bytes `sheet` has; none if the numbers make no size.
    pub fn sheet_bytes(rows: i32, pages: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(pages), whole(16)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4), whole(256)])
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
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        range("chats", &[self.chats], 1..=24)?;
        self.where_at.takes("where_at", Self::where_at_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.chats, self.pages), 4)?;
        self.q.takes("q", Self::q_bytes(self.rows), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
        self.iq.takes("iq", Self::iq_bytes(self.rows), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.rows), 16)?;
        self.picked.takes("picked", Self::picked_bytes(self.rows), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        self.sheet.takes("sheet", Self::sheet_bytes(self.rows, self.pages), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.cards, self.stride))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.cards, self.stride))),
            (Use::In, "where_at", self.where_at.first(Self::where_at_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.chats, self.pages))),
            (Use::In, "q", self.q.first(Self::q_bytes(self.rows))),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.slots))),
            (Use::In, "iq", self.iq.first(Self::iq_bytes(self.rows))),
            (Use::In, "raw", self.raw.first(Self::raw_bytes(self.rows))),
            (Use::Work, "picked", self.picked.first(Self::picked_bytes(self.rows))),
            (Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
            (Use::Work, "sheet", self.sheet.first(Self::sheet_bytes(self.rows, self.pages))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadLong> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadLong {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            pages: self.pages,
            slots: self.slots,
            chats: self.chats,
            where_at: ground.address(self.where_at)?,
            table: ground.address(self.table)?,
            q: ground.address(self.q)?,
            cache: ground.address(self.cache)?,
            iq: ground.address(self.iq)?,
            raw: ground.address(self.raw)?,
            picked: ground.address(self.picked)?,
            scores: ground.address(self.scores)?,
            scratch: ground.address(self.scratch)?,
            sheet: ground.address(self.sheet)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_long)(&raw, queue) }, of.why)
    }
}

/// Nano's long attention by rows: a card makes all queries of the rows it keeps and gives their keys and values to every card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoPass {
    /// 0..=3
    pub rank: i32,
    /// 1..=4. one: a test on one card, without boxes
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
    /// 1..=4096. of one chat, side by side
    pub rows: i32,
    /// 0..=4095. this card keeps rows first .. first + own
    pub first: i32,
    /// 1..=1024
    pub own: i32,
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// 1..=24
    pub chats: i32,
    /// read: i32 [rows][2], at a multiple of 4
    pub where_at: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub places: Spot,
    /// read: i32 [chats][pages], at a multiple of 4
    pub table: Spot,
    /// read: half [own][3072], at a multiple of 16. before their norm
    pub input: Spot,
    /// read: f32 [own][32], at a multiple of 16. the squares of 128 numbers each, 24 of them
    pub sizes: Spot,
    /// read: half [4096][3072], at a multiple of 16. the whole wq
    pub queries: Spot,
    /// read: half [512][3072], at a multiple of 16. wk, wv
    pub keys: Spot,
    /// read: half [132][3072], at a multiple of 16. the index's wk and the weights of its queries
    pub index: Spot,
    /// read: half [512][3072], at a multiple of 16. the index's wq times the weight of the norm in front of it
    pub asks: Spot,
    /// read: f32 [2][512], at a multiple of 16. a column's sum of `asks`, and the index's wq by the norm's bias
    pub turns: Spot,
    /// read: half [128], at a multiple of 16
    pub kw: Spot,
    /// read: half [128], at a multiple of 16
    pub kb: Spot,
    /// read and written: half [slots][640], at a multiple of 16; may be missing. K256 V256 index K128, on card 0
    pub cache0: Option<Spot>,
    /// read and written: half [slots][640], at a multiple of 16; may be missing
    pub cache1: Option<Spot>,
    /// read and written: half [slots][640], at a multiple of 16; may be missing
    pub cache2: Option<Spot>,
    /// read and written: half [slots][640], at a multiple of 16; may be missing
    pub cache3: Option<Spot>,
    /// work space: half [own][4096], at a multiple of 16
    pub q: Spot,
    /// work space: half [own][512], at a multiple of 16
    pub iq: Spot,
    /// work space: f32 [own][8], at a multiple of 16
    pub known: Spot,
    /// work space: i32 [own][2048], at a multiple of 16
    pub picked: Spot,
    /// work space: i32 [160][16384], at a multiple of 4
    pub lists: Spot,
    /// work space: half [own][pages][16], at a multiple of 16
    pub sheet: Spot,
    /// written: half [own][4096], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoPass {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    first: i32,
    own: i32,
    pages: i32,
    slots: i32,
    chats: i32,
    where_at: u64,
    places: u64,
    table: u64,
    input: u64,
    sizes: u64,
    queries: u64,
    keys: u64,
    index: u64,
    asks: u64,
    turns: u64,
    kw: u64,
    kb: u64,
    cache0: u64,
    cache1: u64,
    cache2: u64,
    cache3: u64,
    q: u64,
    iq: u64,
    known: u64,
    picked: u64,
    lists: u64,
    sheet: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoPass>() == 256 && std::mem::offset_of!(RawNanoPass, output) == 248);

impl NanoPass {
    pub const NAME: &'static str = "attention_nano_pass";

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

    /// So many bytes `where_at` has; none if the numbers make no size.
    pub fn where_at_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(chats: i32, pages: i32) -> Option<u64> {
        bytes(32, &[whole(chats), whole(pages)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(own: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(3072)])
    }

    /// So many bytes `sizes` has; none if the numbers make no size.
    pub fn sizes_bytes(own: i32) -> Option<u64> {
        bytes(32, &[whole(own), whole(32)])
    }

    /// So many bytes `queries` has; none if the numbers make no size.
    pub fn queries_bytes() -> Option<u64> {
        bytes(16, &[whole(4096), whole(3072)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(3072)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes() -> Option<u64> {
        bytes(16, &[whole(132), whole(3072)])
    }

    /// So many bytes `asks` has; none if the numbers make no size.
    pub fn asks_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(3072)])
    }

    /// So many bytes `turns` has; none if the numbers make no size.
    pub fn turns_bytes() -> Option<u64> {
        bytes(32, &[whole(2), whole(512)])
    }

    /// So many bytes `kw` has; none if the numbers make no size.
    pub fn kw_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `kb` has; none if the numbers make no size.
    pub fn kb_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `cache0` has; none if the numbers make no size.
    pub fn cache0_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(640)])
    }

    /// So many bytes `cache1` has; none if the numbers make no size.
    pub fn cache1_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(640)])
    }

    /// So many bytes `cache2` has; none if the numbers make no size.
    pub fn cache2_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(640)])
    }

    /// So many bytes `cache3` has; none if the numbers make no size.
    pub fn cache3_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(640)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(own: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(4096)])
    }

    /// So many bytes `iq` has; none if the numbers make no size.
    pub fn iq_bytes(own: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(512)])
    }

    /// So many bytes `known` has; none if the numbers make no size.
    pub fn known_bytes(own: i32) -> Option<u64> {
        bytes(32, &[whole(own), whole(8)])
    }

    /// So many bytes `picked` has; none if the numbers make no size.
    pub fn picked_bytes(own: i32) -> Option<u64> {
        bytes(32, &[whole(own), whole(2048)])
    }

    /// So many bytes `lists` has; none if the numbers make no size.
    pub fn lists_bytes() -> Option<u64> {
        bytes(32, &[whole(160), whole(16384)])
    }

    /// So many bytes `sheet` has; none if the numbers make no size.
    pub fn sheet_bytes(own: i32, pages: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(pages), whole(16)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(own: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(4096)])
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
        range("rows", &[self.rows], 1..=4096)?;
        range("first", &[self.first], 0..=4095)?;
        range("own", &[self.own], 1..=1024)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        range("chats", &[self.chats], 1..=24)?;
        self.where_at.takes("where_at", Self::where_at_bytes(self.rows), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.chats, self.pages), 4)?;
        self.input.takes("input", Self::input_bytes(self.own), 16)?;
        self.sizes.takes("sizes", Self::sizes_bytes(self.own), 16)?;
        self.queries.takes("queries", Self::queries_bytes(), 16)?;
        self.keys.takes("keys", Self::keys_bytes(), 16)?;
        self.index.takes("index", Self::index_bytes(), 16)?;
        self.asks.takes("asks", Self::asks_bytes(), 16)?;
        self.turns.takes("turns", Self::turns_bytes(), 16)?;
        self.kw.takes("kw", Self::kw_bytes(), 16)?;
        self.kb.takes("kb", Self::kb_bytes(), 16)?;
        self.cache0.map_or(Ok(()), |spot| spot.takes("cache0", Self::cache0_bytes(self.slots), 16))?;
        self.cache1.map_or(Ok(()), |spot| spot.takes("cache1", Self::cache1_bytes(self.slots), 16))?;
        self.cache2.map_or(Ok(()), |spot| spot.takes("cache2", Self::cache2_bytes(self.slots), 16))?;
        self.cache3.map_or(Ok(()), |spot| spot.takes("cache3", Self::cache3_bytes(self.slots), 16))?;
        self.q.takes("q", Self::q_bytes(self.own), 16)?;
        self.iq.takes("iq", Self::iq_bytes(self.own), 16)?;
        self.known.takes("known", Self::known_bytes(self.own), 16)?;
        self.picked.takes("picked", Self::picked_bytes(self.own), 16)?;
        self.lists.takes("lists", Self::lists_bytes(), 4)?;
        self.sheet.takes("sheet", Self::sheet_bytes(self.own, self.pages), 16)?;
        self.output.takes("output", Self::output_bytes(self.own), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.box0.map(|spot| (Use::InOut, "box0", spot.first(Self::box0_bytes(self.cards, self.stride)))),
            self.box1.map(|spot| (Use::InOut, "box1", spot.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "where_at", self.where_at.first(Self::where_at_bytes(self.rows)))),
            Some((Use::In, "places", self.places.first(Self::places_bytes(self.rows)))),
            Some((Use::In, "table", self.table.first(Self::table_bytes(self.chats, self.pages)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.own)))),
            Some((Use::In, "sizes", self.sizes.first(Self::sizes_bytes(self.own)))),
            Some((Use::In, "queries", self.queries.first(Self::queries_bytes()))),
            Some((Use::In, "keys", self.keys.first(Self::keys_bytes()))),
            Some((Use::In, "index", self.index.first(Self::index_bytes()))),
            Some((Use::In, "asks", self.asks.first(Self::asks_bytes()))),
            Some((Use::In, "turns", self.turns.first(Self::turns_bytes()))),
            Some((Use::In, "kw", self.kw.first(Self::kw_bytes()))),
            Some((Use::In, "kb", self.kb.first(Self::kb_bytes()))),
            self.cache0.map(|spot| (Use::InOut, "cache0", spot.first(Self::cache0_bytes(self.slots)))),
            self.cache1.map(|spot| (Use::InOut, "cache1", spot.first(Self::cache1_bytes(self.slots)))),
            self.cache2.map(|spot| (Use::InOut, "cache2", spot.first(Self::cache2_bytes(self.slots)))),
            self.cache3.map(|spot| (Use::InOut, "cache3", spot.first(Self::cache3_bytes(self.slots)))),
            Some((Use::Work, "q", self.q.first(Self::q_bytes(self.own)))),
            Some((Use::Work, "iq", self.iq.first(Self::iq_bytes(self.own)))),
            Some((Use::Work, "known", self.known.first(Self::known_bytes(self.own)))),
            Some((Use::Work, "picked", self.picked.first(Self::picked_bytes(self.own)))),
            Some((Use::Work, "lists", self.lists.first(Self::lists_bytes()))),
            Some((Use::Work, "sheet", self.sheet.first(Self::sheet_bytes(self.own, self.pages)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.own)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoPass> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoPass {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: self.box0.map_or(Ok(0), |spot| ground.address(spot))?,
            box1: self.box1.map_or(Ok(0), |spot| ground.address(spot))?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            first: self.first,
            own: self.own,
            pages: self.pages,
            slots: self.slots,
            chats: self.chats,
            where_at: ground.address(self.where_at)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            input: ground.address(self.input)?,
            sizes: ground.address(self.sizes)?,
            queries: ground.address(self.queries)?,
            keys: ground.address(self.keys)?,
            index: ground.address(self.index)?,
            asks: ground.address(self.asks)?,
            turns: ground.address(self.turns)?,
            kw: ground.address(self.kw)?,
            kb: ground.address(self.kb)?,
            cache0: self.cache0.map_or(Ok(0), |spot| ground.address(spot))?,
            cache1: self.cache1.map_or(Ok(0), |spot| ground.address(spot))?,
            cache2: self.cache2.map_or(Ok(0), |spot| ground.address(spot))?,
            cache3: self.cache3.map_or(Ok(0), |spot| ground.address(spot))?,
            q: ground.address(self.q)?,
            iq: ground.address(self.iq)?,
            known: ground.address(self.known)?,
            picked: ground.address(self.picked)?,
            lists: ground.address(self.lists)?,
            sheet: ground.address(self.sheet)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_pass)(&raw, queue) }, of.why)
    }
}

/// The index's queries and the norm in front of them as one matrix, for nano_pass: once, when the weights are there
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoPassAsks {
    /// read: half [512][3072], at a multiple of 16
    pub matrix: Spot,
    /// read: half [3072], at a multiple of 16
    pub weight: Spot,
    /// read: half [3072], at a multiple of 16
    pub bias: Spot,
    /// written: half [512][3072], at a multiple of 16
    pub asks: Spot,
    /// written: f32 [2][512], at a multiple of 4
    pub turns: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoPassAsks {
    matrix: u64,
    weight: u64,
    bias: u64,
    asks: u64,
    turns: u64,
}
const _: () = assert!(size_of::<RawNanoPassAsks>() == 40 && std::mem::offset_of!(RawNanoPassAsks, turns) == 32);

impl NanoPassAsks {
    pub const NAME: &'static str = "attention_nano_pass_asks";

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(3072)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(3072)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(3072)])
    }

    /// So many bytes `asks` has; none if the numbers make no size.
    pub fn asks_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(3072)])
    }

    /// So many bytes `turns` has; none if the numbers make no size.
    pub fn turns_bytes() -> Option<u64> {
        bytes(32, &[whole(2), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.asks.takes("asks", Self::asks_bytes(), 16)?;
        self.turns.takes("turns", Self::turns_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::Out, "asks", self.asks.first(Self::asks_bytes())),
            (Use::Out, "turns", self.turns.first(Self::turns_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoPassAsks> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoPassAsks {
            matrix: ground.address(self.matrix)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            asks: ground.address(self.asks)?,
            turns: ground.address(self.turns)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_pass_asks)(&raw, queue) }, of.why)
    }
}

/// Choose individual causal positions by four weighted rectified dots
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseMqa {
    /// 1..=4096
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
    /// read: half [slots][640], at a multiple of 16
    pub cache: Spot,
    /// work space: i32 [rows][2048], at a multiple of 4
    pub picked: Spot,
    /// work space: f32 [rows][2048], at a multiple of 4
    pub scores: Spot,
    /// written: half [rows][heads][256], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSparseMqa {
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
const _: () = assert!(size_of::<RawSparseMqa>() == 96 && std::mem::offset_of!(RawSparseMqa, output) == 88);

impl SparseMqa {
    pub const NAME: &'static str = "attention_sparse_mqa";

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
        bytes(16, &[whole(slots), whole(640)])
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
        range("rows", &[self.rows], 1..=4096)?;
        range("heads", &[self.heads], 4..=8)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        range("chats", &[self.chats], 1..=24)?;
        self.where_at.takes("where_at", Self::where_at_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.chats, self.pages), 4)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.iq.takes("iq", Self::iq_bytes(self.rows), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.rows), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.slots), 16)?;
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSparseMqa> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSparseMqa {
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

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sparse_mqa)(&raw, queue) }, of.why)
    }
}

/// Eight local index heads and their weights in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentAsk {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][1280], at a multiple of 16
    pub low: Spot,
    /// read: half [1024][1280], at a multiple of 16
    pub matrix: Spot,
    /// read: f32 [rows][64], at a multiple of 4. 32 cosines then 32 sines at the absolute position
    pub angles: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [8][5120], at a multiple of 16
    pub project: Spot,
    /// written: half [rows][8][128], at a multiple of 16. MX4 rounded, expanded to half
    pub query: Spot,
    /// written: half [rows][8], at a multiple of 16. includes the factor 1/64
    pub weights: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentAsk {
    rows: i32,
    low: u64,
    matrix: u64,
    angles: u64,
    hidden: u64,
    project: u64,
    query: u64,
    weights: u64,
}
const _: () = assert!(size_of::<RawLatentAsk>() == 64 && std::mem::offset_of!(RawLatentAsk, weights) == 56);

impl LatentAsk {
    pub const NAME: &'static str = "attention_latent_ask";

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(1280)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `project` has; none if the numbers make no size.
    pub fn project_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(5120)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.low.takes("low", Self::low_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.project.takes("project", Self::project_bytes(), 16)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "low", self.low.first(Self::low_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "project", self.project.first(Self::project_bytes())),
            (Use::Out, "query", self.query.first(Self::query_bytes(self.rows))),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentAsk> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentAsk {
            rows: self.rows,
            low: ground.address(self.low)?,
            matrix: ground.address(self.matrix)?,
            angles: ground.address(self.angles)?,
            hidden: ground.address(self.hidden)?,
            project: ground.address(self.project)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_ask)(&raw, queue) }, of.why)
    }
}

/// Index clock, eight local index heads and their weights in one launch (six rows)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentRoundAsk {
    /// 1..=6
    pub rows: i32,
    pub narrow: bool,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: half [rows][1280], at a multiple of 16
    pub low: Spot,
    /// read: half [1024][1280], at a multiple of 16
    pub matrix: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [8][5120], at a multiple of 16
    pub project: Spot,
    /// written: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// written: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// written: u64 [4], at a multiple of 8
    pub stats: Spot,
    /// written: half [6][8][128], at a multiple of 16
    pub query: Spot,
    /// written: half [6][8], at a multiple of 16
    pub weights: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentRoundAsk {
    rows: i32,
    narrow: i32,
    meta: u64,
    low: u64,
    matrix: u64,
    hidden: u64,
    project: u64,
    positions: u64,
    valid: u64,
    stats: u64,
    query: u64,
    weights: u64,
}
const _: () = assert!(size_of::<RawLatentRoundAsk>() == 88 && std::mem::offset_of!(RawLatentRoundAsk, weights) == 80);

impl LatentRoundAsk {
    pub const NAME: &'static str = "attention_latent_round_ask";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(1280)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `project` has; none if the numbers make no size.
    pub fn project_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(5120)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `stats` has; none if the numbers make no size.
    pub fn stats_bytes() -> Option<u64> {
        bytes(64, &[whole(4)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.low.takes("low", Self::low_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.project.takes("project", Self::project_bytes(), 16)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.stats.takes("stats", Self::stats_bytes(), 8)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "low", self.low.first(Self::low_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "project", self.project.first(Self::project_bytes())),
            (Use::Out, "positions", self.positions.first(Self::positions_bytes())),
            (Use::Out, "valid", self.valid.first(Self::valid_bytes())),
            (Use::Out, "stats", self.stats.first(Self::stats_bytes())),
            (Use::Out, "query", self.query.first(Self::query_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentRoundAsk> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentRoundAsk {
            rows: self.rows,
            narrow: i32::from(self.narrow),
            meta: ground.address(self.meta)?,
            low: ground.address(self.low)?,
            matrix: ground.address(self.matrix)?,
            hidden: ground.address(self.hidden)?,
            project: ground.address(self.project)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            stats: ground.address(self.stats)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_round_ask)(&raw, queue) }, of.why)
    }
}

/// Four 320-column query products, turn and MX4, forty weight splits
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptAsk {
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][1280], at a multiple of 16
    pub low: Spot,
    /// read: half [1024][1280], at a multiple of 16
    pub matrix: Spot,
    /// read: f32 [rows][64], at a multiple of 4. 32 cosines then 32 sines at the absolute position
    pub angles: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [8][5120], at a multiple of 16
    pub project: Spot,
    /// written: half [rows][8][128], at a multiple of 16. MX4 rounded, expanded to half
    pub query: Spot,
    /// written: half [rows][8], at a multiple of 16. includes the factor 1/64
    pub weights: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptAsk {
    rows: i32,
    low: u64,
    matrix: u64,
    angles: u64,
    hidden: u64,
    project: u64,
    query: u64,
    weights: u64,
}
const _: () = assert!(size_of::<RawLatentPromptAsk>() == 64 && std::mem::offset_of!(RawLatentPromptAsk, weights) == 56);

impl LatentPromptAsk {
    pub const NAME: &'static str = "attention_latent_prompt_ask";

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(1280)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `project` has; none if the numbers make no size.
    pub fn project_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(5120)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.low.takes("low", Self::low_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.project.takes("project", Self::project_bytes(), 16)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "low", self.low.first(Self::low_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "project", self.project.first(Self::project_bytes())),
            (Use::Out, "query", self.query.first(Self::query_bytes(self.rows))),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptAsk> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptAsk {
            rows: self.rows,
            low: ground.address(self.low)?,
            matrix: ground.address(self.matrix)?,
            angles: ground.address(self.angles)?,
            hidden: ground.address(self.hidden)?,
            project: ground.address(self.project)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_ask)(&raw, queue) }, of.why)
    }
}

/// Q8 projection and query RMS on six rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentSplit {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=6
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [1280][5120], at a multiple of 16
    pub qa: Spot,
    /// read: half [1280][160][2], at a multiple of 16
    pub qa_scale: Spot,
    /// read: u8 [512][5120], at a multiple of 16
    pub kv: Spot,
    /// read: half [512][160][2], at a multiple of 16
    pub kv_scale: Spot,
    /// read: f32 [1280], at a multiple of 4
    pub norm: Spot,
    /// read and written: u16 [6][1792], at a multiple of 16
    pub box0: Spot,
    /// read and written: u16 [6][1792], at a multiple of 16
    pub box1: Spot,
    /// read and written: u16 [6][1792], at a multiple of 16
    pub box2: Spot,
    /// read and written: u16 [6][1792], at a multiple of 16
    pub box3: Spot,
    /// written: half [6][1280], at a multiple of 16
    pub low: Spot,
    /// written: half [6][512], at a multiple of 16
    pub raw: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentSplit {
    status: u64,
    rows: i32,
    rank: i32,
    hidden: u64,
    qa: u64,
    qa_scale: u64,
    kv: u64,
    kv_scale: u64,
    norm: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    low: u64,
    raw: u64,
}
const _: () = assert!(size_of::<RawLatentSplit>() == 112 && std::mem::offset_of!(RawLatentSplit, raw) == 104);

impl LatentSplit {
    pub const NAME: &'static str = "attention_latent_split";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `qa` has; none if the numbers make no size.
    pub fn qa_bytes() -> Option<u64> {
        bytes(8, &[whole(1280), whole(5120)])
    }

    /// So many bytes `qa_scale` has; none if the numbers make no size.
    pub fn qa_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(1280), whole(160), whole(2)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(5120)])
    }

    /// So many bytes `kv_scale` has; none if the numbers make no size.
    pub fn kv_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(160), whole(2)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(1280)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1792)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1792)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1792)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1792)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1280)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=6)?;
        range("rank", &[self.rank], 0..=3)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.qa.takes("qa", Self::qa_bytes(), 16)?;
        self.qa_scale.takes("qa_scale", Self::qa_scale_bytes(), 16)?;
        self.kv.takes("kv", Self::kv_bytes(), 16)?;
        self.kv_scale.takes("kv_scale", Self::kv_scale_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "qa", self.qa.first(Self::qa_bytes())),
            (Use::In, "qa_scale", self.qa_scale.first(Self::qa_scale_bytes())),
            (Use::In, "kv", self.kv.first(Self::kv_bytes())),
            (Use::In, "kv_scale", self.kv_scale.first(Self::kv_scale_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes())),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes())),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes())),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes())),
            (Use::Out, "low", self.low.first(Self::low_bytes())),
            (Use::Out, "raw", self.raw.first(Self::raw_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentSplit> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentSplit {
            status: ground.address(self.status)?,
            rows: self.rows,
            rank: self.rank,
            hidden: ground.address(self.hidden)?,
            qa: ground.address(self.qa)?,
            qa_scale: ground.address(self.qa_scale)?,
            kv: ground.address(self.kv)?,
            kv_scale: ground.address(self.kv_scale)?,
            norm: ground.address(self.norm)?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            low: ground.address(self.low)?,
            raw: ground.address(self.raw)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_split)(&raw, queue) }, of.why)
    }
}

/// Six rows to 16 local heads
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentQuery {
    /// read: half [6][1280], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [8192][640], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [8192][40], at a multiple of 4
    pub high0: Spot,
    /// read: half [8192][40][2], at a multiple of 16
    pub scale0: Spot,
    /// written: half [6][8192], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentQuery {
    hidden: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentQuery>() == 40 && std::mem::offset_of!(RawLatentQuery, output) == 32);

impl LatentQuery {
    pub const NAME: &'static str = "attention_latent_query";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1280)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(8192), whole(640)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(8192), whole(40)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(40), whole(2)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8192)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.hidden.takes("hidden", Self::hidden_bytes(), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 4)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentQuery> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentQuery {
            hidden: ground.address(self.hidden)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_query)(&raw, queue) }, of.why)
    }
}

/// latent_split and latent_query in one launch: the second projection's weights come while the first one's parts are on the wires
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentQueries {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=6
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [1280][5120], at a multiple of 16
    pub qa: Spot,
    /// read: half [1280][160][2], at a multiple of 16
    pub qa_scale: Spot,
    /// read: u8 [512][5120], at a multiple of 16
    pub kv: Spot,
    /// read: half [512][160][2], at a multiple of 16
    pub kv_scale: Spot,
    /// read: f32 [1280], at a multiple of 16
    pub norm: Spot,
    /// read: u8 [8192][640], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [8192][40], at a multiple of 16
    pub high0: Spot,
    /// read: half [8192][40][2], at a multiple of 16
    pub scale0: Spot,
    /// read and written: u16 [6][1792], at a multiple of 16
    pub box0: Spot,
    /// read and written: u16 [6][1792], at a multiple of 16
    pub box1: Spot,
    /// read and written: u16 [6][1792], at a multiple of 16
    pub box2: Spot,
    /// read and written: u16 [6][1792], at a multiple of 16
    pub box3: Spot,
    /// read and written: u32 [4], at a multiple of 4. zero before and after
    pub work: Spot,
    /// written: half [6][1280], at a multiple of 16
    pub low: Spot,
    /// written: half [6][512], at a multiple of 16
    pub raw: Spot,
    /// written: half [6][8192], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentQueries {
    status: u64,
    rows: i32,
    rank: i32,
    hidden: u64,
    qa: u64,
    qa_scale: u64,
    kv: u64,
    kv_scale: u64,
    norm: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    work: u64,
    low: u64,
    raw: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentQueries>() == 152 && std::mem::offset_of!(RawLatentQueries, output) == 144);

impl LatentQueries {
    pub const NAME: &'static str = "attention_latent_queries";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `qa` has; none if the numbers make no size.
    pub fn qa_bytes() -> Option<u64> {
        bytes(8, &[whole(1280), whole(5120)])
    }

    /// So many bytes `qa_scale` has; none if the numbers make no size.
    pub fn qa_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(1280), whole(160), whole(2)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(5120)])
    }

    /// So many bytes `kv_scale` has; none if the numbers make no size.
    pub fn kv_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(160), whole(2)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(1280)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(8192), whole(640)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(8192), whole(40)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(40), whole(2)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1792)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1792)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1792)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1792)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(4)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1280)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(512)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8192)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=6)?;
        range("rank", &[self.rank], 0..=3)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.qa.takes("qa", Self::qa_bytes(), 16)?;
        self.qa_scale.takes("qa_scale", Self::qa_scale_bytes(), 16)?;
        self.kv.takes("kv", Self::kv_bytes(), 16)?;
        self.kv_scale.takes("kv_scale", Self::kv_scale_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 4)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "qa", self.qa.first(Self::qa_bytes())),
            (Use::In, "qa_scale", self.qa_scale.first(Self::qa_scale_bytes())),
            (Use::In, "kv", self.kv.first(Self::kv_bytes())),
            (Use::In, "kv_scale", self.kv_scale.first(Self::kv_scale_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes())),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes())),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes())),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes())),
            (Use::InOut, "work", self.work.first(Self::work_bytes())),
            (Use::Out, "low", self.low.first(Self::low_bytes())),
            (Use::Out, "raw", self.raw.first(Self::raw_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentQueries> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentQueries {
            status: ground.address(self.status)?,
            rows: self.rows,
            rank: self.rank,
            hidden: ground.address(self.hidden)?,
            qa: ground.address(self.qa)?,
            qa_scale: ground.address(self.qa_scale)?,
            kv: ground.address(self.kv)?,
            kv_scale: ground.address(self.kv_scale)?,
            norm: ground.address(self.norm)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            work: ground.address(self.work)?,
            low: ground.address(self.low)?,
            raw: ground.address(self.raw)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_queries)(&raw, queue) }, of.why)
    }
}

/// Two groups of eight heads in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentGroups {
    /// read: half [6][8192], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [1024][2048], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [1024][128], at a multiple of 4
    pub high0: Spot,
    /// read: half [1024][128][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [1024][2048], at a multiple of 16
    pub codes1: Spot,
    /// read: u32 [1024][128], at a multiple of 4
    pub high1: Spot,
    /// read: half [1024][128][2], at a multiple of 16
    pub scale1: Spot,
    /// written: half [6][2048], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentGroups {
    hidden: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentGroups>() == 64 && std::mem::offset_of!(RawLatentGroups, output) == 56);

impl LatentGroups {
    pub const NAME: &'static str = "attention_latent_groups";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8192)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(1024), whole(2048)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(1024), whole(128)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(128), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(1024), whole(2048)])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes() -> Option<u64> {
        bytes(32, &[whole(1024), whole(128)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(128), whole(2)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.hidden.takes("hidden", Self::hidden_bytes(), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 4)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.high1.takes("high1", Self::high1_bytes(), 4)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::In, "codes1", self.codes1.first(Self::codes1_bytes())),
            (Use::In, "high1", self.high1.first(Self::high1_bytes())),
            (Use::In, "scale1", self.scale1.first(Self::scale1_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentGroups> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentGroups {
            hidden: ground.address(self.hidden)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            high1: ground.address(self.high1)?,
            scale1: ground.address(self.scale1)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_groups)(&raw, queue) }, of.why)
    }
}

/// Six partial rows before the board sum
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentBack {
    /// read: half [6][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [5120][1024], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [5120][64], at a multiple of 4
    pub high0: Spot,
    /// read: half [5120][64][2], at a multiple of 16
    pub scale0: Spot,
    /// written: half [6][5120], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentBack {
    hidden: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentBack>() == 40 && std::mem::offset_of!(RawLatentBack, output) == 32);

impl LatentBack {
    pub const NAME: &'static str = "attention_latent_back";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(2048)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(5120), whole(1024)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(5120), whole(64)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(5120), whole(64), whole(2)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.hidden.takes("hidden", Self::hidden_bytes(), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 4)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentBack> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentBack {
            hidden: ground.address(self.hidden)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_back)(&raw, queue) }, of.why)
    }
}

/// This card's quarter of the four keys and the value of six rows' Engram
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentEngram {
    /// read: half [6][6144], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [6400][3072], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [6400][192], at a multiple of 4
    pub high0: Spot,
    /// read: half [6400][192][2], at a multiple of 16
    pub scale0: Spot,
    /// written: half [6][6400], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentEngram {
    hidden: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentEngram>() == 40 && std::mem::offset_of!(RawLatentEngram, output) == 32);

impl LatentEngram {
    pub const NAME: &'static str = "attention_latent_engram";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(6144)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(6400), whole(3072)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(6400), whole(192)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(6400), whole(192), whole(2)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(6400)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.hidden.takes("hidden", Self::hidden_bytes(), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 4)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentEngram> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentEngram {
            hidden: ground.address(self.hidden)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_engram)(&raw, queue) }, of.why)
    }
}

/// Quarter Q8 split projection and norm for up to eight rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightSplit {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// 0..=3
    pub rank: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [1280][5120], at a multiple of 16
    pub qa: Spot,
    /// read: half [1280][160][2], at a multiple of 16
    pub qa_scale: Spot,
    /// read: u8 [512][5120], at a multiple of 16
    pub kv: Spot,
    /// read: half [512][160][2], at a multiple of 16
    pub kv_scale: Spot,
    /// read: f32 [1280], at a multiple of 4
    pub norm: Spot,
    /// read and written: u16 [8][1792], at a multiple of 16
    pub box0: Spot,
    /// read and written: u16 [8][1792], at a multiple of 16
    pub box1: Spot,
    /// read and written: u16 [8][1792], at a multiple of 16
    pub box2: Spot,
    /// read and written: u16 [8][1792], at a multiple of 16
    pub box3: Spot,
    /// written: half [8][1280], at a multiple of 16
    pub low: Spot,
    /// written: half [8][512], at a multiple of 16
    pub raw: Spot,
}

#[repr(C)]
pub(crate) struct RawEightSplit {
    status: u64,
    rows: i32,
    rank: i32,
    hidden: u64,
    qa: u64,
    qa_scale: u64,
    kv: u64,
    kv_scale: u64,
    norm: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    low: u64,
    raw: u64,
}
const _: () = assert!(size_of::<RawEightSplit>() == 112 && std::mem::offset_of!(RawEightSplit, raw) == 104);

impl EightSplit {
    pub const NAME: &'static str = "attention_eight_split";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `qa` has; none if the numbers make no size.
    pub fn qa_bytes() -> Option<u64> {
        bytes(8, &[whole(1280), whole(5120)])
    }

    /// So many bytes `qa_scale` has; none if the numbers make no size.
    pub fn qa_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(1280), whole(160), whole(2)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(5120)])
    }

    /// So many bytes `kv_scale` has; none if the numbers make no size.
    pub fn kv_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(160), whole(2)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(1280)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1792)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1792)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1792)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1792)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1280)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        range("rank", &[self.rank], 0..=3)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.qa.takes("qa", Self::qa_bytes(), 16)?;
        self.qa_scale.takes("qa_scale", Self::qa_scale_bytes(), 16)?;
        self.kv.takes("kv", Self::kv_bytes(), 16)?;
        self.kv_scale.takes("kv_scale", Self::kv_scale_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "qa", self.qa.first(Self::qa_bytes())),
            (Use::In, "qa_scale", self.qa_scale.first(Self::qa_scale_bytes())),
            (Use::In, "kv", self.kv.first(Self::kv_bytes())),
            (Use::In, "kv_scale", self.kv_scale.first(Self::kv_scale_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes())),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes())),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes())),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes())),
            (Use::Out, "low", self.low.first(Self::low_bytes())),
            (Use::Out, "raw", self.raw.first(Self::raw_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightSplit> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightSplit {
            status: ground.address(self.status)?,
            rows: self.rows,
            rank: self.rank,
            hidden: ground.address(self.hidden)?,
            qa: ground.address(self.qa)?,
            qa_scale: ground.address(self.qa_scale)?,
            kv: ground.address(self.kv)?,
            kv_scale: ground.address(self.kv_scale)?,
            norm: ground.address(self.norm)?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            low: ground.address(self.low)?,
            raw: ground.address(self.raw)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_split)(&raw, queue) }, of.why)
    }
}

/// All Q8 split tiles on one rank for up to eight rows, using a local box
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightSolo {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [1280][5120], at a multiple of 16
    pub qa: Spot,
    /// read: half [1280][160][2], at a multiple of 16
    pub qa_scale: Spot,
    /// read: u8 [512][5120], at a multiple of 16
    pub kv: Spot,
    /// read: half [512][160][2], at a multiple of 16
    pub kv_scale: Spot,
    /// read: f32 [1280], at a multiple of 4
    pub norm: Spot,
    /// work space: u16 [8][1792], at a multiple of 16
    pub work: Spot,
    /// written: half [8][1280], at a multiple of 16
    pub low: Spot,
    /// written: half [8][512], at a multiple of 16
    pub raw: Spot,
}

#[repr(C)]
pub(crate) struct RawEightSolo {
    status: u64,
    rows: i32,
    hidden: u64,
    qa: u64,
    qa_scale: u64,
    kv: u64,
    kv_scale: u64,
    norm: u64,
    work: u64,
    low: u64,
    raw: u64,
}
const _: () = assert!(size_of::<RawEightSolo>() == 88 && std::mem::offset_of!(RawEightSolo, raw) == 80);

impl EightSolo {
    pub const NAME: &'static str = "attention_eight_solo";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `qa` has; none if the numbers make no size.
    pub fn qa_bytes() -> Option<u64> {
        bytes(8, &[whole(1280), whole(5120)])
    }

    /// So many bytes `qa_scale` has; none if the numbers make no size.
    pub fn qa_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(1280), whole(160), whole(2)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(5120)])
    }

    /// So many bytes `kv_scale` has; none if the numbers make no size.
    pub fn kv_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(160), whole(2)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(1280)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1792)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1280)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.qa.takes("qa", Self::qa_bytes(), 16)?;
        self.qa_scale.takes("qa_scale", Self::qa_scale_bytes(), 16)?;
        self.kv.takes("kv", Self::kv_bytes(), 16)?;
        self.kv_scale.takes("kv_scale", Self::kv_scale_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "qa", self.qa.first(Self::qa_bytes())),
            (Use::In, "qa_scale", self.qa_scale.first(Self::qa_scale_bytes())),
            (Use::In, "kv", self.kv.first(Self::kv_bytes())),
            (Use::In, "kv_scale", self.kv_scale.first(Self::kv_scale_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::Work, "work", self.work.first(Self::work_bytes())),
            (Use::Out, "low", self.low.first(Self::low_bytes())),
            (Use::Out, "raw", self.raw.first(Self::raw_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightSolo> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightSolo {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            qa: ground.address(self.qa)?,
            qa_scale: ground.address(self.qa_scale)?,
            kv: ground.address(self.kv)?,
            kv_scale: ground.address(self.kv_scale)?,
            norm: ground.address(self.norm)?,
            work: ground.address(self.work)?,
            low: ground.address(self.low)?,
            raw: ground.address(self.raw)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_solo)(&raw, queue) }, of.why)
    }
}

/// Eight rows to 16 local heads
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightQuery {
    /// read: half [8][1280], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [8192][640], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [8192][40], at a multiple of 4
    pub high0: Spot,
    /// read: half [8192][40][2], at a multiple of 16
    pub scale0: Spot,
    /// written: half [8][8192], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawEightQuery {
    hidden: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawEightQuery>() == 40 && std::mem::offset_of!(RawEightQuery, output) == 32);

impl EightQuery {
    pub const NAME: &'static str = "attention_eight_query";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1280)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(8192), whole(640)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(8192), whole(40)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(40), whole(2)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(8192)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.hidden.takes("hidden", Self::hidden_bytes(), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 4)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightQuery> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightQuery {
            hidden: ground.address(self.hidden)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_query)(&raw, queue) }, of.why)
    }
}

/// Two groups of eight heads in one launch, up to eight rows, with optional late hyper-connection coefficients on block 64
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightGroups {
    /// 1..=8
    pub rows: i32,
    /// read: half [rows][8192], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [1024][2048], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [1024][128], at a multiple of 4
    pub high0: Spot,
    /// read: half [1024][128][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [1024][2048], at a multiple of 16
    pub codes1: Spot,
    /// read: u32 [1024][128], at a multiple of 4
    pub high1: Spot,
    /// read: half [1024][128][2], at a multiple of 16
    pub scale1: Spot,
    /// written: half [8][2048], at a multiple of 16
    pub output: Spot,
    /// 0..=8
    pub late: i32,
    /// read: f32 [8][80][32], at a multiple of 16; may be missing
    pub sums: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing
    pub half: Option<Spot>,
    /// written: f32 [late][4], at a multiple of 16; may be missing
    pub pre: Option<Spot>,
    /// written: f32 [late][20], at a multiple of 16; may be missing
    pub mix: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawEightGroups {
    rows: i32,
    hidden: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    output: u64,
    late: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawEightGroups>() == 112 && std::mem::offset_of!(RawEightGroups, mix) == 104);

impl EightGroups {
    pub const NAME: &'static str = "attention_eight_groups";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8192)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(1024), whole(2048)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(1024), whole(128)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(128), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(1024), whole(2048)])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes() -> Option<u64> {
        bytes(32, &[whole(1024), whole(128)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(128), whole(2)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(2048)])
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
    pub fn pre_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 4)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.high1.takes("high1", Self::high1_bytes(), 4)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        range("late", &[self.late], 0..=8)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(), 16))?;
        self.half.map_or(Ok(()), |spot| spot.takes("half", Self::half_bytes(), 256))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.late), 16))?;
        self.mix.map_or(Ok(()), |spot| spot.takes("mix", Self::mix_bytes(self.late), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "codes0", self.codes0.first(Self::codes0_bytes()))),
            Some((Use::In, "high0", self.high0.first(Self::high0_bytes()))),
            Some((Use::In, "scale0", self.scale0.first(Self::scale0_bytes()))),
            Some((Use::In, "codes1", self.codes1.first(Self::codes1_bytes()))),
            Some((Use::In, "high1", self.high1.first(Self::high1_bytes()))),
            Some((Use::In, "scale1", self.scale1.first(Self::scale1_bytes()))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes()))),
            self.sums.map(|spot| (Use::In, "sums", spot.first(Self::sums_bytes()))),
            self.half.map(|spot| (Use::In, "half", spot.first(Self::half_bytes()))),
            self.pre.map(|spot| (Use::Out, "pre", spot.first(Self::pre_bytes(self.late)))),
            self.mix.map(|spot| (Use::Out, "mix", spot.first(Self::mix_bytes(self.late)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightGroups> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightGroups {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            high1: ground.address(self.high1)?,
            scale1: ground.address(self.scale1)?,
            output: ground.address(self.output)?,
            late: self.late,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            half: self.half.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: self.mix.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_groups)(&raw, queue) }, of.why)
    }
}

/// Eight partial rows before the board sum
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightBack {
    /// read: half [8][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [5120][1024], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [5120][64], at a multiple of 4
    pub high0: Spot,
    /// read: half [5120][64][2], at a multiple of 16
    pub scale0: Spot,
    /// written: half [8][5120], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawEightBack {
    hidden: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawEightBack>() == 40 && std::mem::offset_of!(RawEightBack, output) == 32);

impl EightBack {
    pub const NAME: &'static str = "attention_eight_back";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(2048)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(5120), whole(1024)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(5120), whole(64)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(5120), whole(64), whole(2)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.hidden.takes("hidden", Self::hidden_bytes(), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 4)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightBack> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightBack {
            hidden: ground.address(self.hidden)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_back)(&raw, queue) }, of.why)
    }
}

/// This card's quarter of the four keys and the value of eight rows' Engram
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightEngram {
    /// read: half [8][6144], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [6400][3072], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [6400][192], at a multiple of 4
    pub high0: Spot,
    /// read: half [6400][192][2], at a multiple of 16
    pub scale0: Spot,
    /// written: half [8][6400], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawEightEngram {
    hidden: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawEightEngram>() == 40 && std::mem::offset_of!(RawEightEngram, output) == 32);

impl EightEngram {
    pub const NAME: &'static str = "attention_eight_engram";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(6144)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(6400), whole(3072)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(6400), whole(192)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(6400), whole(192), whole(2)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(6400)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.hidden.takes("hidden", Self::hidden_bytes(), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 4)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes())),
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "high0", self.high0.first(Self::high0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightEngram> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightEngram {
            hidden: ground.address(self.hidden)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_engram)(&raw, queue) }, of.why)
    }
}

/// Paired compressor of keys, six-row tiles
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPair {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u16 [64][2][8][2][320][8], at a multiple of 16
    pub matrix: Spot,
    /// read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPair {
    rows: i32,
    hidden: u64,
    matrix: u64,
    state: u64,
}
const _: () = assert!(size_of::<RawLatentPair>() == 32 && std::mem::offset_of!(RawLatentPair, state) == 24);

impl LatentPair {
    pub const NAME: &'static str = "attention_latent_pair";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(64), whole(2), whole(8), whole(2), whole(320), whole(8)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPair> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPair {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            state: ground.address(self.state)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_pair)(&raw, queue) }, of.why)
    }
}

/// Single compressor of keys, six-row tiles
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentSingle {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [512][5120], at a multiple of 16
    pub matrix: Spot,
    /// read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentSingle {
    rows: i32,
    hidden: u64,
    matrix: u64,
    state: u64,
}
const _: () = assert!(size_of::<RawLatentSingle>() == 32 && std::mem::offset_of!(RawLatentSingle, state) == 24);

impl LatentSingle {
    pub const NAME: &'static str = "attention_latent_single";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(5120)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentSingle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentSingle {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            state: ground.address(self.state)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_single)(&raw, queue) }, of.why)
    }
}

/// Paired compressor of keys, sixteen-row tiles
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptPair {
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u16 [64][2][8][2][320][8], at a multiple of 16
    pub matrix: Spot,
    /// read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptPair {
    rows: i32,
    hidden: u64,
    matrix: u64,
    state: u64,
}
const _: () = assert!(size_of::<RawLatentPromptPair>() == 32 && std::mem::offset_of!(RawLatentPromptPair, state) == 24);

impl LatentPromptPair {
    pub const NAME: &'static str = "attention_latent_prompt_pair";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(64), whole(2), whole(8), whole(2), whole(320), whole(8)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptPair> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptPair {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            state: ground.address(self.state)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_pair)(&raw, queue) }, of.why)
    }
}

/// Single compressor of keys, 128-row tiles
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptSingle {
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [512][5120], at a multiple of 16
    pub matrix: Spot,
    /// read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptSingle {
    rows: i32,
    hidden: u64,
    matrix: u64,
    state: u64,
}
const _: () = assert!(size_of::<RawLatentPromptSingle>() == 32 && std::mem::offset_of!(RawLatentPromptSingle, state) == 24);

impl LatentPromptSingle {
    pub const NAME: &'static str = "attention_latent_prompt_single";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(5120)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptSingle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptSingle {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            state: ground.address(self.state)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_single)(&raw, queue) }, of.why)
    }
}

/// RMS, group-start rotation and NV4/MX4 store of the compressed keys, six-row tiles
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentStore {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=4092
    pub rows: i32,
    /// 1..=2
    pub ratio: i32,
    /// 1..=1048576
    pub groups: i32,
    /// read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [rows + 1][64], at a multiple of 4. previous position last
    pub angles: Spot,
    /// read: f32 [512], at a multiple of 4
    pub norm: Spot,
    /// read: f32 [128], at a multiple of 4
    pub key_norm: Spot,
    /// read: f32 [8][4][16][32][4], at a multiple of 4
    pub wk: Spot,
    /// read: f32 [2][512], at a multiple of 4; may be missing
    pub partial: Option<Spot>,
    /// written: f32 [rows + 1][2][512], at a multiple of 4; may be missing
    pub candidates: Option<Spot>,
    /// read and written: u64 [3], at a multiple of 8; may be missing
    pub metadata: Option<Spot>,
    /// read: u64 [1], at a multiple of 8; may be missing
    pub start: Option<Spot>,
    /// read and written: u8 [groups][68], at a multiple of 16
    pub index: Spot,
    /// read and written: u8 [groups][288], at a multiple of 16
    pub cache: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub compact: Spot,
    /// written: half [rows][128], at a multiple of 16
    pub turned: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentStore {
    status: u64,
    rows: i32,
    ratio: i32,
    groups: i32,
    state: u64,
    positions: u64,
    valid: u64,
    angles: u64,
    norm: u64,
    key_norm: u64,
    wk: u64,
    partial: u64,
    candidates: u64,
    metadata: u64,
    start: u64,
    index: u64,
    cache: u64,
    compact: u64,
    turned: u64,
}
const _: () = assert!(size_of::<RawLatentStore>() == 144 && std::mem::offset_of!(RawLatentStore, turned) == 136);

impl LatentStore {
    pub const NAME: &'static str = "attention_latent_store";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(1)), whole(64)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `key_norm` has; none if the numbers make no size.
    pub fn key_norm_bytes() -> Option<u64> {
        bytes(32, &[whole(128)])
    }

    /// So many bytes `wk` has; none if the numbers make no size.
    pub fn wk_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(4), whole(16), whole(32), whole(4)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes() -> Option<u64> {
        bytes(32, &[whole(2), whole(512)])
    }

    /// So many bytes `candidates` has; none if the numbers make no size.
    pub fn candidates_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(1)), whole(2), whole(512)])
    }

    /// So many bytes `metadata` has; none if the numbers make no size.
    pub fn metadata_bytes() -> Option<u64> {
        bytes(64, &[whole(3)])
    }

    /// So many bytes `start` has; none if the numbers make no size.
    pub fn start_bytes() -> Option<u64> {
        bytes(64, &[whole(1)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(68)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(288)])
    }

    /// So many bytes `compact` has; none if the numbers make no size.
    pub fn compact_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `turned` has; none if the numbers make no size.
    pub fn turned_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=4092)?;
        range("ratio", &[self.ratio], 1..=2)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.key_norm.takes("key_norm", Self::key_norm_bytes(), 4)?;
        self.wk.takes("wk", Self::wk_bytes(), 4)?;
        self.partial.map_or(Ok(()), |spot| spot.takes("partial", Self::partial_bytes(), 4))?;
        self.candidates.map_or(Ok(()), |spot| spot.takes("candidates", Self::candidates_bytes(self.rows), 4))?;
        self.metadata.map_or(Ok(()), |spot| spot.takes("metadata", Self::metadata_bytes(), 8))?;
        self.start.map_or(Ok(()), |spot| spot.takes("start", Self::start_bytes(), 8))?;
        self.index.takes("index", Self::index_bytes(self.groups), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.compact.takes("compact", Self::compact_bytes(self.rows), 16)?;
        self.turned.takes("turned", Self::turned_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "state", self.state.first(Self::state_bytes(self.rows)))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "key_norm", self.key_norm.first(Self::key_norm_bytes()))),
            Some((Use::In, "wk", self.wk.first(Self::wk_bytes()))),
            self.partial.map(|spot| (Use::In, "partial", spot.first(Self::partial_bytes()))),
            self.candidates.map(|spot| (Use::Out, "candidates", spot.first(Self::candidates_bytes(self.rows)))),
            self.metadata.map(|spot| (Use::InOut, "metadata", spot.first(Self::metadata_bytes()))),
            self.start.map(|spot| (Use::In, "start", spot.first(Self::start_bytes()))),
            Some((Use::InOut, "index", self.index.first(Self::index_bytes(self.groups)))),
            Some((Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.groups)))),
            Some((Use::Out, "compact", self.compact.first(Self::compact_bytes(self.rows)))),
            Some((Use::Out, "turned", self.turned.first(Self::turned_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentStore> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentStore {
            status: ground.address(self.status)?,
            rows: self.rows,
            ratio: self.ratio,
            groups: self.groups,
            state: ground.address(self.state)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            norm: ground.address(self.norm)?,
            key_norm: ground.address(self.key_norm)?,
            wk: ground.address(self.wk)?,
            partial: self.partial.map_or(Ok(0), |spot| ground.address(spot))?,
            candidates: self.candidates.map_or(Ok(0), |spot| ground.address(spot))?,
            metadata: self.metadata.map_or(Ok(0), |spot| ground.address(spot))?,
            start: self.start.map_or(Ok(0), |spot| ground.address(spot))?,
            index: ground.address(self.index)?,
            cache: ground.address(self.cache)?,
            compact: ground.address(self.compact)?,
            turned: ground.address(self.turned)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_store)(&raw, queue) }, of.why)
    }
}

/// Window only, six rows through inverse rotation and FP8
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentNear {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// read: half [6][16][512], at a multiple of 16
    pub query: Spot,
    /// read: half [6][512], at a multiple of 16
    pub raw: Spot,
    /// read: f32 [512], at a multiple of 4
    pub norm: Spot,
    /// read and written: half [256][512], at a multiple of 16
    pub ring: Spot,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// read: f32 [6][64], at a multiple of 4
    pub angles: Spot,
    /// written: half [6][16][512], at a multiple of 16
    pub output: Spot,
    /// 0..=6
    pub late: i32,
    /// read: f32 [6][80][32], at a multiple of 16; may be missing
    pub sums: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing
    pub half: Option<Spot>,
    /// written: f32 [late][4], at a multiple of 16; may be missing
    pub pre: Option<Spot>,
    /// written: f32 [late][20], at a multiple of 16; may be missing
    pub mix: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawLatentNear {
    status: u64,
    query: u64,
    raw: u64,
    norm: u64,
    ring: u64,
    positions: u64,
    valid: u64,
    sink: u64,
    angles: u64,
    output: u64,
    late: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawLatentNear>() == 120 && std::mem::offset_of!(RawLatentNear, mix) == 112);

impl LatentNear {
    pub const NAME: &'static str = "attention_latent_near";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(16), whole(512)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(512)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(16), whole(512)])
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
    pub fn pre_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.angles.takes("angles", Self::angles_bytes(), 4)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        range("late", &[self.late], 0..=6)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(), 16))?;
        self.half.map_or(Ok(()), |spot| spot.takes("half", Self::half_bytes(), 256))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.late), 16))?;
        self.mix.map_or(Ok(()), |spot| spot.takes("mix", Self::mix_bytes(self.late), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "query", self.query.first(Self::query_bytes()))),
            Some((Use::In, "raw", self.raw.first(Self::raw_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::InOut, "ring", self.ring.first(Self::ring_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::In, "sink", self.sink.first(Self::sink_bytes()))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes()))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes()))),
            self.sums.map(|spot| (Use::In, "sums", spot.first(Self::sums_bytes()))),
            self.half.map(|spot| (Use::In, "half", spot.first(Self::half_bytes()))),
            self.pre.map(|spot| (Use::Out, "pre", spot.first(Self::pre_bytes(self.late)))),
            self.mix.map(|spot| (Use::Out, "mix", spot.first(Self::mix_bytes(self.late)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentNear> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentNear {
            status: ground.address(self.status)?,
            query: ground.address(self.query)?,
            raw: ground.address(self.raw)?,
            norm: ground.address(self.norm)?,
            ring: ground.address(self.ring)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            sink: ground.address(self.sink)?,
            angles: ground.address(self.angles)?,
            output: ground.address(self.output)?,
            late: self.late,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            half: self.half.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: self.mix.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_near)(&raw, queue) }, of.why)
    }
}

/// Window and compressed keys, six rows through inverse rotation and FP8
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentRead {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// read: half [6][16][512], at a multiple of 16
    pub query: Spot,
    /// read: half [6][512], at a multiple of 16
    pub raw: Spot,
    /// read: f32 [512], at a multiple of 4
    pub norm: Spot,
    /// read and written: half [256][512], at a multiple of 16
    pub ring: Spot,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// read: f32 [6][64], at a multiple of 4
    pub angles: Spot,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: i32 [6][512], at a multiple of 4. absolute ids in cache, -1 for unused
    pub chosen: Spot,
    /// read: u8 [groups][288], at a multiple of 16
    pub cache: Spot,
    /// read and written: u32 [6][16][640], at a multiple of 4. all bits set before and after
    pub scores: Spot,
    /// read and written: u32 [6][2][4], at a multiple of 4. zero before and after
    pub taken: Spot,
    /// read and written: half [7][512], at a multiple of 16. last row always zero
    pub made: Spot,
    /// written: half [6][16][512], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentRead {
    status: u64,
    query: u64,
    raw: u64,
    norm: u64,
    ring: u64,
    positions: u64,
    valid: u64,
    sink: u64,
    angles: u64,
    groups: i32,
    ratio: i32,
    chosen: u64,
    cache: u64,
    scores: u64,
    taken: u64,
    made: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentRead>() == 128 && std::mem::offset_of!(RawLatentRead, output) == 120);

impl LatentRead {
    pub const NAME: &'static str = "attention_latent_read";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(16), whole(512)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(512)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(288)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(16), whole(640)])
    }

    /// So many bytes `taken` has; none if the numbers make no size.
    pub fn taken_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(2), whole(4)])
    }

    /// So many bytes `made` has; none if the numbers make no size.
    pub fn made_bytes() -> Option<u64> {
        bytes(16, &[whole(7), whole(512)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(16), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.angles.takes("angles", Self::angles_bytes(), 4)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.chosen.takes("chosen", Self::chosen_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.taken.takes("taken", Self::taken_bytes(), 4)?;
        self.made.takes("made", Self::made_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "query", self.query.first(Self::query_bytes())),
            (Use::In, "raw", self.raw.first(Self::raw_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::InOut, "ring", self.ring.first(Self::ring_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::In, "sink", self.sink.first(Self::sink_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes())),
            (Use::In, "chosen", self.chosen.first(Self::chosen_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups))),
            (Use::InOut, "scores", self.scores.first(Self::scores_bytes())),
            (Use::InOut, "taken", self.taken.first(Self::taken_bytes())),
            (Use::InOut, "made", self.made.first(Self::made_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentRead {
            status: ground.address(self.status)?,
            query: ground.address(self.query)?,
            raw: ground.address(self.raw)?,
            norm: ground.address(self.norm)?,
            ring: ground.address(self.ring)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            sink: ground.address(self.sink)?,
            angles: ground.address(self.angles)?,
            groups: self.groups,
            ratio: self.ratio,
            chosen: ground.address(self.chosen)?,
            cache: ground.address(self.cache)?,
            scores: ground.address(self.scores)?,
            taken: ground.address(self.taken)?,
            made: ground.address(self.made)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_read)(&raw, queue) }, of.why)
    }
}

/// Score eight heads and post striped partials, six rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentSeek {
    /// 0..=3
    pub rank: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: half [6][8][128], at a multiple of 16
    pub query: Spot,
    /// read: half [6][8], at a multiple of 16
    pub weights: Spot,
    /// read: u8 [groups][68], at a multiple of 16
    pub index: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub box2: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub box3: Spot,
    /// read and written: u64 [4], at a multiple of 8
    pub stats: Spot,
    /// written: i32 [12294], at a multiple of 4
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentSeek {
    rank: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    query: u64,
    weights: u64,
    index: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    stats: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawLatentSeek>() == 104 && std::mem::offset_of!(RawLatentSeek, counts) == 96);

impl LatentSeek {
    pub const NAME: &'static str = "attention_latent_seek";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(68)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `stats` has; none if the numbers make no size.
    pub fn stats_bytes() -> Option<u64> {
        bytes(64, &[whole(4)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(12294)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(), 16)?;
        self.index.takes("index", Self::index_bytes(self.groups), 16)?;
        self.box0.takes("box0", Self::box0_bytes(self.groups), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.groups), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.groups), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.groups), 16)?;
        self.stats.takes("stats", Self::stats_bytes(), 8)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::In, "query", self.query.first(Self::query_bytes())),
            (Use::In, "weights", self.weights.first(Self::weights_bytes())),
            (Use::In, "index", self.index.first(Self::index_bytes(self.groups))),
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.groups))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.groups))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.groups))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.groups))),
            (Use::InOut, "stats", self.stats.first(Self::stats_bytes())),
            (Use::Out, "counts", self.counts.first(Self::counts_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentSeek> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentSeek {
            rank: self.rank,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
            index: ground.address(self.index)?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            stats: ground.address(self.stats)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_seek)(&raw, queue) }, of.why)
    }
}

/// Sum the four ranks and histogram the local quarter, six rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentOwn {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub inbox: Spot,
    /// read and written: i32 [12294], at a multiple of 4
    pub counts: Spot,
    /// written: u16 [6][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentOwn {
    status: u64,
    rank: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    inbox: u64,
    counts: u64,
    sums: u64,
}
const _: () = assert!(size_of::<RawLatentOwn>() == 64 && std::mem::offset_of!(RawLatentOwn, sums) == 56);

impl LatentOwn {
    pub const NAME: &'static str = "attention_latent_own";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `inbox` has; none if the numbers make no size.
    pub fn inbox_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(12294)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.inbox.takes("inbox", Self::inbox_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::InOut, "inbox", self.inbox.first(Self::inbox_bytes(self.groups))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
            (Use::Out, "sums", self.sums.first(Self::sums_bytes(self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentOwn> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentOwn {
            status: ground.address(self.status)?,
            rank: self.rank,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            inbox: ground.address(self.inbox)?,
            counts: ground.address(self.counts)?,
            sums: ground.address(self.sums)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_own)(&raw, queue) }, of.why)
    }
}

/// Send at most 1024 local contenders per row, six rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentSend {
    /// 0..=3
    pub rank: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// behind latent_share: its tables must have come before the counts have
    pub told: bool,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: u16 [6][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
    /// read and written: i32 [12294], at a multiple of 4
    pub counts: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail3: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentSend {
    rank: i32,
    groups: i32,
    ratio: i32,
    told: i32,
    positions: u64,
    valid: u64,
    sums: u64,
    counts: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
}
const _: () = assert!(size_of::<RawLatentSend>() == 80 && std::mem::offset_of!(RawLatentSend, mail3) == 72);

impl LatentSend {
    pub const NAME: &'static str = "attention_latent_send";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(12294)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::In, "sums", self.sums.first(Self::sums_bytes(self.groups))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
            (Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes())),
            (Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes())),
            (Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes())),
            (Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentSend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentSend {
            rank: self.rank,
            groups: self.groups,
            ratio: self.ratio,
            told: i32::from(self.told),
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            sums: ground.address(self.sums)?,
            counts: ground.address(self.counts)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_send)(&raw, queue) }, of.why)
    }
}

/// Sum the four ranks, optionally share tables, and send at most 1024 local contenders per row, six rows, in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentContend {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub inbox: Spot,
    /// read and written: i32 [12294], at a multiple of 4
    pub counts: Spot,
    /// work space: u16 [6][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail3: Spot,
    /// written: u16 [6][up(groups, 512) / 4], at a multiple of 16; may be missing
    pub table0: Option<Spot>,
    /// written: u16 [6][up(groups, 512) / 4], at a multiple of 16; may be missing
    pub table1: Option<Spot>,
    /// written: u16 [6][up(groups, 512) / 4], at a multiple of 16; may be missing
    pub table2: Option<Spot>,
    /// written: u16 [6][up(groups, 512) / 4], at a multiple of 16; may be missing
    pub table3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawLatentContend {
    status: u64,
    rank: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    inbox: u64,
    counts: u64,
    sums: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    table0: u64,
    table1: u64,
    table2: u64,
    table3: u64,
}
const _: () = assert!(size_of::<RawLatentContend>() == 128 && std::mem::offset_of!(RawLatentContend, table3) == 120);

impl LatentContend {
    pub const NAME: &'static str = "attention_latent_contend";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `inbox` has; none if the numbers make no size.
    pub fn inbox_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(12294)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `table0` has; none if the numbers make no size.
    pub fn table0_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table1` has; none if the numbers make no size.
    pub fn table1_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table2` has; none if the numbers make no size.
    pub fn table2_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table3` has; none if the numbers make no size.
    pub fn table3_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.inbox.takes("inbox", Self::inbox_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.table0.map_or(Ok(()), |spot| spot.takes("table0", Self::table0_bytes(self.groups), 16))?;
        self.table1.map_or(Ok(()), |spot| spot.takes("table1", Self::table1_bytes(self.groups), 16))?;
        self.table2.map_or(Ok(()), |spot| spot.takes("table2", Self::table2_bytes(self.groups), 16))?;
        self.table3.map_or(Ok(()), |spot| spot.takes("table3", Self::table3_bytes(self.groups), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::InOut, "inbox", self.inbox.first(Self::inbox_bytes(self.groups)))),
            Some((Use::InOut, "counts", self.counts.first(Self::counts_bytes()))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.groups)))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            Some((Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes()))),
            Some((Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes()))),
            self.table0.map(|spot| (Use::Out, "table0", spot.first(Self::table0_bytes(self.groups)))),
            self.table1.map(|spot| (Use::Out, "table1", spot.first(Self::table1_bytes(self.groups)))),
            self.table2.map(|spot| (Use::Out, "table2", spot.first(Self::table2_bytes(self.groups)))),
            self.table3.map(|spot| (Use::Out, "table3", spot.first(Self::table3_bytes(self.groups)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentContend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentContend {
            status: ground.address(self.status)?,
            rank: self.rank,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            inbox: ground.address(self.inbox)?,
            counts: ground.address(self.counts)?,
            sums: ground.address(self.sums)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            table0: self.table0.map_or(Ok(0), |spot| ground.address(spot))?,
            table1: self.table1.map_or(Ok(0), |spot| ground.address(spot))?,
            table2: self.table2.map_or(Ok(0), |spot| ground.address(spot))?,
            table3: self.table3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_contend)(&raw, queue) }, of.why)
    }
}

/// Select 512 by score then lower id and return in position order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentBest {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=524800
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail: Spot,
    /// written: i32 [6][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentBest {
    status: u64,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    mail: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawLatentBest>() == 48 && std::mem::offset_of!(RawLatentBest, chosen) == 40);

impl LatentBest {
    pub const NAME: &'static str = "attention_latent_best";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("groups", &[self.groups], 1..=524800)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.chosen.takes("chosen", Self::chosen_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::Out, "chosen", self.chosen.first(Self::chosen_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentBest> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentBest {
            status: ground.address(self.status)?,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            mail: ground.address(self.mail)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_best)(&raw, queue) }, of.why)
    }
}

/// Select 512 by score then lower id, return in position order, and remap through layer 20 blocks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentBestRemap {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=6
    pub rows: i32,
    /// 1..=16384
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail: Spot,
    /// read: i32 [rows][2048], at a multiple of 4
    pub blocks: Spot,
    /// written: i32 [6][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentBestRemap {
    status: u64,
    rows: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    mail: u64,
    blocks: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawLatentBestRemap>() == 64 && std::mem::offset_of!(RawLatentBestRemap, chosen) == 56);

impl LatentBestRemap {
    pub const NAME: &'static str = "attention_latent_best_remap";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=6)?;
        range("groups", &[self.groups], 1..=16384)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.blocks.takes("blocks", Self::blocks_bytes(self.rows), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::In, "blocks", self.blocks.first(Self::blocks_bytes(self.rows))),
            (Use::Out, "chosen", self.chosen.first(Self::chosen_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentBestRemap> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentBestRemap {
            status: ground.address(self.status)?,
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            mail: ground.address(self.mail)?,
            blocks: ground.address(self.blocks)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_best_remap)(&raw, queue) }, of.why)
    }
}

/// Six rows beyond the bitmap of latent_best, four radix digits then sort 512
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentWide {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 524801..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail: Spot,
    /// written: i32 [6][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentWide {
    status: u64,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    mail: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawLatentWide>() == 48 && std::mem::offset_of!(RawLatentWide, chosen) == 40);

impl LatentWide {
    pub const NAME: &'static str = "attention_latent_wide";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("groups", &[self.groups], 524801..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.chosen.takes("chosen", Self::chosen_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
            (Use::Out, "chosen", self.chosen.first(Self::chosen_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentWide> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentWide {
            status: ground.address(self.status)?,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            mail: ground.address(self.mail)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_wide)(&raw, queue) }, of.why)
    }
}

/// RMS normalization of 128 columns with four ordered sums per lane
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentNorm128 {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][128], at a multiple of 16
    pub input: Spot,
    /// read: f32 [128], at a multiple of 4
    pub weight: Spot,
    /// written: half [rows][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentNorm128 {
    rows: i32,
    input: u64,
    weight: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentNorm128>() == 32 && std::mem::offset_of!(RawLatentNorm128, output) == 24);

impl LatentNorm128 {
    pub const NAME: &'static str = "attention_latent_norm128";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(32, &[whole(128)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentNorm128> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentNorm128 {
            rows: self.rows,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_norm128)(&raw, queue) }, of.why)
    }
}

/// RMS normalization of 512 columns with four ordered sums per lane
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentNorm512 {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][512], at a multiple of 16
    pub input: Spot,
    /// read: f32 [512], at a multiple of 4
    pub weight: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentNorm512 {
    rows: i32,
    input: u64,
    weight: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentNorm512>() == 32 && std::mem::offset_of!(RawLatentNorm512, output) == 24);

impl LatentNorm512 {
    pub const NAME: &'static str = "attention_latent_norm512";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentNorm512> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentNorm512 {
            rows: self.rows,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_norm512)(&raw, queue) }, of.why)
    }
}

/// RMS normalization of 1280 columns with four ordered sums per lane
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentNorm1280 {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][1280], at a multiple of 16
    pub input: Spot,
    /// read: f32 [1280], at a multiple of 4
    pub weight: Spot,
    /// written: half [rows][1280], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentNorm1280 {
    rows: i32,
    input: u64,
    weight: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentNorm1280>() == 32 && std::mem::offset_of!(RawLatentNorm1280, output) == 24);

impl LatentNorm1280 {
    pub const NAME: &'static str = "attention_latent_norm1280";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(32, &[whole(1280)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentNorm1280> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentNorm1280 {
            rows: self.rows,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_norm1280)(&raw, queue) }, of.why)
    }
}

/// Normalize, rotate last 64, round in groups of 128 to E4M3
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentWindow {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][512], at a multiple of 16
    pub input: Spot,
    /// read: f32 [512], at a multiple of 4
    pub weight: Spot,
    /// read: f32 [rows][64], at a multiple of 4
    pub angles: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentWindow {
    rows: i32,
    input: u64,
    weight: u64,
    angles: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentWindow>() == 40 && std::mem::offset_of!(RawLatentWindow, output) == 32);

impl LatentWindow {
    pub const NAME: &'static str = "attention_latent_window";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentWindow> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentWindow {
            rows: self.rows,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            angles: ground.address(self.angles)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_window)(&raw, queue) }, of.why)
    }
}

/// FEW_ROWS, one or two dense projections, input-major weights
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentFew {
    /// 1..=4092
    pub rows: i32,
    /// 64..=15360. multiple of 64
    pub inner: i32,
    /// 8..=129280. multiple of 8, includes a quarter or the full shared vocabulary
    pub columns: i32,
    /// 1..=2
    pub groups: i32,
    /// 0..=2
    pub tile: i32,
    /// read: half [rows][groups][inner], at a multiple of 16
    pub input: Spot,
    /// read: half [inner][groups][columns], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][groups][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentFew {
    rows: i32,
    inner: i32,
    columns: i32,
    groups: i32,
    tile: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentFew>() == 48 && std::mem::offset_of!(RawLatentFew, output) == 40);

impl LatentFew {
    pub const NAME: &'static str = "attention_latent_few";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, groups: i32, inner: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(groups), whole(inner)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(inner: i32, groups: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(inner), whole(groups), whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, groups: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(groups), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("inner", &[self.inner], 64..=15360)?;
        range("columns", &[self.columns], 8..=129280)?;
        range("groups", &[self.groups], 1..=2)?;
        range("tile", &[self.tile], 0..=2)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.groups, self.inner), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.inner, self.groups, self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.groups, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.groups, self.inner))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.inner, self.groups, self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.groups, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentFew> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentFew {
            rows: self.rows,
            inner: self.inner,
            columns: self.columns,
            groups: self.groups,
            tile: self.tile,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_few)(&raw, queue) }, of.why)
    }
}

/// Turn the queries and dot with the window and the chosen groups
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentScores {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [rows][64], at a multiple of 4
    pub angles: Spot,
    /// read: half [256][512], at a multiple of 16
    pub ring: Spot,
    /// read: half [rows][512], at a multiple of 16
    pub window: Spot,
    /// read: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
    /// read: u8 [groups][288], at a multiple of 16
    pub cache: Spot,
    /// read: half [rows][16][512], at a multiple of 16
    pub query: Spot,
    /// written: f32 [rows][16][640], at a multiple of 4
    pub scores: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentScores {
    rows: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    angles: u64,
    ring: u64,
    window: u64,
    chosen: u64,
    cache: u64,
    query: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawLatentScores>() == 88 && std::mem::offset_of!(RawLatentScores, scores) == 80);

impl LatentScores {
    pub const NAME: &'static str = "attention_latent_scores";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `window` has; none if the numbers make no size.
    pub fn window_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(288)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(512)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16), whole(640)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        self.window.takes("window", Self::window_bytes(self.rows), 16)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::In, "ring", self.ring.first(Self::ring_bytes())),
            (Use::In, "window", self.window.first(Self::window_bytes(self.rows))),
            (Use::In, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups))),
            (Use::In, "query", self.query.first(Self::query_bytes(self.rows))),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentScores> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentScores {
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            ring: ground.address(self.ring)?,
            window: ground.address(self.window)?,
            chosen: ground.address(self.chosen)?,
            cache: ground.address(self.cache)?,
            query: ground.address(self.query)?,
            scores: ground.address(self.scores)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_scores)(&raw, queue) }, of.why)
    }
}

/// Sink softmax, multiply by the same keys, inverse turn and FP8 rounding
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentValues {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [rows][64], at a multiple of 4
    pub angles: Spot,
    /// read: half [256][512], at a multiple of 16
    pub ring: Spot,
    /// read: half [rows][512], at a multiple of 16
    pub window: Spot,
    /// read: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
    /// read: u8 [groups][288], at a multiple of 16
    pub cache: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// read: f32 [rows][16][640], at a multiple of 4
    pub scores: Spot,
    /// written: half [rows][16][512], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentValues {
    rows: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    angles: u64,
    ring: u64,
    window: u64,
    chosen: u64,
    cache: u64,
    sink: u64,
    scores: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentValues>() == 96 && std::mem::offset_of!(RawLatentValues, output) == 88);

impl LatentValues {
    pub const NAME: &'static str = "attention_latent_values";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `window` has; none if the numbers make no size.
    pub fn window_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(288)])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16), whole(640)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        self.window.takes("window", Self::window_bytes(self.rows), 16)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::In, "ring", self.ring.first(Self::ring_bytes())),
            (Use::In, "window", self.window.first(Self::window_bytes(self.rows))),
            (Use::In, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups))),
            (Use::In, "sink", self.sink.first(Self::sink_bytes())),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentValues> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentValues {
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            ring: ground.address(self.ring)?,
            window: ground.address(self.window)?,
            chosen: ground.address(self.chosen)?,
            cache: ground.address(self.cache)?,
            sink: ground.address(self.sink)?,
            scores: ground.address(self.scores)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_values)(&raw, queue) }, of.why)
    }
}

/// Commit the tail of one consecutive prefix after reading the old window
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPublish {
    /// 1..=4092
    pub rows: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: half [rows][512], at a multiple of 16
    pub window: Spot,
    /// read and written: half [256][512], at a multiple of 16
    pub ring: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPublish {
    rows: i32,
    positions: u64,
    window: u64,
    ring: u64,
}
const _: () = assert!(size_of::<RawLatentPublish>() == 32 && std::mem::offset_of!(RawLatentPublish, ring) == 24);

impl LatentPublish {
    pub const NAME: &'static str = "attention_latent_publish";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `window` has; none if the numbers make no size.
    pub fn window_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.window.takes("window", Self::window_bytes(self.rows), 16)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "window", self.window.first(Self::window_bytes(self.rows))),
            (Use::InOut, "ring", self.ring.first(Self::ring_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPublish> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPublish {
            rows: self.rows,
            positions: ground.address(self.positions)?,
            window: ground.address(self.window)?,
            ring: ground.address(self.ring)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_publish)(&raw, queue) }, of.why)
    }
}

/// Initialize prompt histograms and missing choices
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentClear {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4
    pub state: Spot,
    /// written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentClear {
    rows: i32,
    groups: i32,
    state: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawLatentClear>() == 24 && std::mem::offset_of!(RawLatentClear, chosen) == 16);

impl LatentClear {
    pub const NAME: &'static str = "attention_latent_clear";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32, groups: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(whole(516), times(whole(132), over(up(whole(groups), whole(16384)), whole(16384))))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.state.takes("state", Self::state_bytes(self.rows, self.groups), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::Out, "state", self.state.first(Self::state_bytes(self.rows, self.groups))),
            (Use::Out, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentClear> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentClear {
            rows: self.rows,
            groups: self.groups,
            state: ground.address(self.state)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_clear)(&raw, queue) }, of.why)
    }
}

/// High byte histogram and direct output up to 512 visible groups
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentHigh {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=1048576
    pub stride: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: half [rows][stride], at a multiple of 16
    pub scores: Spot,
    /// read and written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4
    pub state: Spot,
    /// read and written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentHigh {
    rows: i32,
    groups: i32,
    stride: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    scores: u64,
    state: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawLatentHigh>() == 56 && std::mem::offset_of!(RawLatentHigh, chosen) == 48);

impl LatentHigh {
    pub const NAME: &'static str = "attention_latent_high";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, stride: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(stride)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32, groups: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(whole(516), times(whole(132), over(up(whole(groups), whole(16384)), whole(16384))))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("stride", &[self.stride], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.stride), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows, self.groups), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows, self.stride))),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.rows, self.groups))),
            (Use::InOut, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentHigh> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentHigh {
            rows: self.rows,
            groups: self.groups,
            stride: self.stride,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            scores: ground.address(self.scores)?,
            state: ground.address(self.state)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_high)(&raw, queue) }, of.why)
    }
}

/// Threshold bin and low byte histograms
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentLow {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=1048576
    pub stride: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: half [rows][stride], at a multiple of 16
    pub scores: Spot,
    /// read and written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4
    pub state: Spot,
    /// read and written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentLow {
    rows: i32,
    groups: i32,
    stride: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    scores: u64,
    state: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawLatentLow>() == 56 && std::mem::offset_of!(RawLatentLow, chosen) == 48);

impl LatentLow {
    pub const NAME: &'static str = "attention_latent_low";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, stride: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(stride)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32, groups: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(whole(516), times(whole(132), over(up(whole(groups), whole(16384)), whole(16384))))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("stride", &[self.stride], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.stride), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows, self.groups), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows, self.stride))),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.rows, self.groups))),
            (Use::InOut, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentLow> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentLow {
            rows: self.rows,
            groups: self.groups,
            stride: self.stride,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            scores: ground.address(self.scores)?,
            state: ground.address(self.state)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_low)(&raw, queue) }, of.why)
    }
}

/// Count greater and equal scores by segment
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentCounts {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=1048576
    pub stride: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: half [rows][stride], at a multiple of 16
    pub scores: Spot,
    /// read and written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4
    pub state: Spot,
    /// read and written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentCounts {
    rows: i32,
    groups: i32,
    stride: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    scores: u64,
    state: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawLatentCounts>() == 56 && std::mem::offset_of!(RawLatentCounts, chosen) == 48);

impl LatentCounts {
    pub const NAME: &'static str = "attention_latent_counts";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, stride: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(stride)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32, groups: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(whole(516), times(whole(132), over(up(whole(groups), whole(16384)), whole(16384))))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("stride", &[self.stride], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.stride), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows, self.groups), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows, self.stride))),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.rows, self.groups))),
            (Use::InOut, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentCounts> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentCounts {
            rows: self.rows,
            groups: self.groups,
            stride: self.stride,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            scores: ground.address(self.scores)?,
            state: ground.address(self.state)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_counts)(&raw, queue) }, of.why)
    }
}

/// Stable ascending positions of the greatest 512, lower group first on a tie
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPick {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=1048576
    pub stride: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: half [rows][stride], at a multiple of 16
    pub scores: Spot,
    /// read and written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4
    pub state: Spot,
    /// read and written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPick {
    rows: i32,
    groups: i32,
    stride: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    scores: u64,
    state: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawLatentPick>() == 56 && std::mem::offset_of!(RawLatentPick, chosen) == 48);

impl LatentPick {
    pub const NAME: &'static str = "attention_latent_pick";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, stride: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(stride)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32, groups: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(whole(516), times(whole(132), over(up(whole(groups), whole(16384)), whole(16384))))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("stride", &[self.stride], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.stride), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows, self.groups), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows, self.stride))),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.rows, self.groups))),
            (Use::InOut, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPick> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPick {
            rows: self.rows,
            groups: self.groups,
            stride: self.stride,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            scores: ground.address(self.scores)?,
            state: ground.address(self.state)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_pick)(&raw, queue) }, of.why)
    }
}

/// INDEX_PLACE, gather these 560-byte questions in rank order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPack {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][8][128], at a multiple of 16. E2M1 rounded per 32
    pub query: Spot,
    /// read: half [rows][8], at a multiple of 16
    pub weights: Spot,
    /// written: u8 [rows][560], at a multiple of 16
    pub packed: Spot,
    /// read and written: u32 [1], at a multiple of 4. zero at start, nonzero means invalid input, stop
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPack {
    rows: i32,
    query: u64,
    weights: u64,
    packed: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawLatentPack>() == 40 && std::mem::offset_of!(RawLatentPack, status) == 32);

impl LatentPack {
    pub const NAME: &'static str = "attention_latent_pack";

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8)])
    }

    /// So many bytes `packed` has; none if the numbers make no size.
    pub fn packed_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(560)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 16)?;
        self.packed.takes("packed", Self::packed_bytes(self.rows), 16)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "query", self.query.first(Self::query_bytes(self.rows))),
            (Use::In, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::Out, "packed", self.packed.first(Self::packed_bytes(self.rows))),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPack> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPack {
            rows: self.rows,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
            packed: ground.address(self.packed)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_pack)(&raw, queue) }, of.why)
    }
}

/// Score one quarter of the places for four owners
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPlace {
    /// 1..=4092
    pub rows: i32,
    /// 193..=1048576
    pub groups: i32,
    /// 0..=1048576
    pub live: i32,
    /// 0..=3
    pub rank: i32,
    /// 0..=4091. multiple of eight
    pub first: i32,
    /// 1..=4092
    pub count: i32,
    /// 8..=1024. owner rows, multiple of eight, 4*part >= count
    pub part: i32,
    /// 32..=4096. multiple of 32, tile*groups <= 2^25
    pub tile: i32,
    pub orders: [u32; 12],
    /// read: u8 [4][rows][560], at a multiple of 16
    pub asked: Spot,
    /// read: u8 [groups][68], at a multiple of 16
    pub index: Spot,
    /// read and written: half [part][up(groups, 64)], at a multiple of 16
    pub table0: Spot,
    /// read and written: half [part][up(groups, 64)], at a multiple of 16
    pub table1: Spot,
    /// read and written: half [part][up(groups, 64)], at a multiple of 16
    pub table2: Spot,
    /// read and written: half [part][up(groups, 64)], at a multiple of 16
    pub table3: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPlace {
    rows: i32,
    groups: i32,
    live: i32,
    rank: i32,
    first: i32,
    count: i32,
    part: i32,
    tile: i32,
    orders: [u32; 12],
    asked: u64,
    index: u64,
    table0: u64,
    table1: u64,
    table2: u64,
    table3: u64,
}
const _: () = assert!(size_of::<RawLatentPlace>() == 128 && std::mem::offset_of!(RawLatentPlace, table3) == 120);

impl LatentPlace {
    pub const NAME: &'static str = "attention_latent_place";

    /// So many bytes `asked` has; none if the numbers make no size.
    pub fn asked_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(4), whole(rows), whole(560)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(68)])
    }

    /// So many bytes `table0` has; none if the numbers make no size.
    pub fn table0_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `table1` has; none if the numbers make no size.
    pub fn table1_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `table2` has; none if the numbers make no size.
    pub fn table2_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `table3` has; none if the numbers make no size.
    pub fn table3_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(part), up(whole(groups), whole(64))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 193..=1048576)?;
        range("live", &[self.live], 0..=1048576)?;
        range("rank", &[self.rank], 0..=3)?;
        range("first", &[self.first], 0..=4091)?;
        range("count", &[self.count], 1..=4092)?;
        range("part", &[self.part], 8..=1024)?;
        range("tile", &[self.tile], 32..=4096)?;
        self.asked.takes("asked", Self::asked_bytes(self.rows), 16)?;
        self.index.takes("index", Self::index_bytes(self.groups), 16)?;
        self.table0.takes("table0", Self::table0_bytes(self.part, self.groups), 16)?;
        self.table1.takes("table1", Self::table1_bytes(self.part, self.groups), 16)?;
        self.table2.takes("table2", Self::table2_bytes(self.part, self.groups), 16)?;
        self.table3.takes("table3", Self::table3_bytes(self.part, self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "asked", self.asked.first(Self::asked_bytes(self.rows))),
            (Use::In, "index", self.index.first(Self::index_bytes(self.groups))),
            (Use::InOut, "table0", self.table0.first(Self::table0_bytes(self.part, self.groups))),
            (Use::InOut, "table1", self.table1.first(Self::table1_bytes(self.part, self.groups))),
            (Use::InOut, "table2", self.table2.first(Self::table2_bytes(self.part, self.groups))),
            (Use::InOut, "table3", self.table3.first(Self::table3_bytes(self.part, self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPlace> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPlace {
            rows: self.rows,
            groups: self.groups,
            live: self.live,
            rank: self.rank,
            first: self.first,
            count: self.count,
            part: self.part,
            tile: self.tile,
            orders: self.orders,
            asked: ground.address(self.asked)?,
            index: ground.address(self.index)?,
            table0: ground.address(self.table0)?,
            table1: ground.address(self.table1)?,
            table2: ground.address(self.table2)?,
            table3: ground.address(self.table3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_place)(&raw, queue) }, of.why)
    }
}

/// Send each rank's eight-head partials to the owners of these rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPush {
    /// 32..=1024
    pub rows: i32,
    /// 64..=524288
    pub groups: i32,
    /// 0..=524288
    pub live: i32,
    /// 0..=3
    pub rank: i32,
    /// 1..=4294967295
    pub call: u32,
    /// read: half [rows][8][128], at a multiple of 16
    pub query: Spot,
    /// read: half [rows][8], at a multiple of 16
    pub weights: Spot,
    /// read: half [groups][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: u8 [71565312], at a multiple of 256
    pub box0: Spot,
    /// read and written: u8 [71565312], at a multiple of 256
    pub box1: Spot,
    /// read and written: u8 [71565312], at a multiple of 256
    pub box2: Spot,
    /// read and written: u8 [71565312], at a multiple of 256
    pub box3: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPush {
    rows: i32,
    groups: i32,
    live: i32,
    rank: i32,
    call: u32,
    query: u64,
    weights: u64,
    keys: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
}
const _: () = assert!(size_of::<RawLatentPush>() == 80 && std::mem::offset_of!(RawLatentPush, box3) == 72);

impl LatentPush {
    pub const NAME: &'static str = "attention_latent_push";

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(groups), whole(128)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(71565312)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(71565312)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(71565312)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(71565312)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 32..=1024)?;
        range("groups", &[self.groups], 64..=524288)?;
        range("live", &[self.live], 0..=524288)?;
        range("rank", &[self.rank], 0..=3)?;
        range("call", &[self.call], 1..=4294967295)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.groups), 16)?;
        self.box0.takes("box0", Self::box0_bytes(), 256)?;
        self.box1.takes("box1", Self::box1_bytes(), 256)?;
        self.box2.takes("box2", Self::box2_bytes(), 256)?;
        self.box3.takes("box3", Self::box3_bytes(), 256)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "query", self.query.first(Self::query_bytes(self.rows))),
            (Use::In, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::In, "keys", self.keys.first(Self::keys_bytes(self.groups))),
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes())),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes())),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes())),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPush> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPush {
            rows: self.rows,
            groups: self.groups,
            live: self.live,
            rank: self.rank,
            call: self.call,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
            keys: ground.address(self.keys)?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_push)(&raw, queue) }, of.why)
    }
}

/// INDEX_PUSH, add partials in FP32, even widths only
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentTake {
    /// 32..=1024
    pub rows: i32,
    /// 64..=131071
    pub groups: i32,
    /// 0..=3
    pub rank: i32,
    /// 1..=4294967295
    pub call: u32,
    /// 4..=4096. multiple of four
    pub tile: i32,
    /// 1..=4294967295. device cycles
    pub limit: u64,
    /// read: u8 [71565312], at a multiple of 256
    pub inbox: Spot,
    /// written: half [rows / 4][groups], at a multiple of 16
    pub scores: Spot,
    /// read and written: u32 [1], at a multiple of 4. nonzero call number on missing peer, stop
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentTake {
    rows: i32,
    groups: i32,
    rank: i32,
    call: u32,
    tile: i32,
    limit: u64,
    inbox: u64,
    scores: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawLatentTake>() == 56 && std::mem::offset_of!(RawLatentTake, status) == 48);

impl LatentTake {
    pub const NAME: &'static str = "attention_latent_take";

    /// So many bytes `inbox` has; none if the numbers make no size.
    pub fn inbox_bytes() -> Option<u64> {
        bytes(8, &[whole(71565312)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, groups: i32) -> Option<u64> {
        bytes(16, &[over(whole(rows), whole(4)), whole(groups)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 32..=1024)?;
        range("groups", &[self.groups], 64..=131071)?;
        range("rank", &[self.rank], 0..=3)?;
        range("call", &[self.call], 1..=4294967295)?;
        range("tile", &[self.tile], 4..=4096)?;
        range("limit", &[self.limit], 1..=4294967295)?;
        self.inbox.takes("inbox", Self::inbox_bytes(), 256)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.groups), 16)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "inbox", self.inbox.first(Self::inbox_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes(self.rows, self.groups))),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentTake> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentTake {
            rows: self.rows,
            groups: self.groups,
            rank: self.rank,
            call: self.call,
            tile: self.tile,
            limit: self.limit,
            inbox: ground.address(self.inbox)?,
            scores: ground.address(self.scores)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_take)(&raw, queue) }, of.why)
    }
}

/// INDEX_LONG, same piece orders as latent_place, padded even score stride
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentLong {
    /// 32..=1024
    pub rows: i32,
    /// 131072..=524288
    pub groups: i32,
    /// 0..=3
    pub rank: i32,
    /// 1..=4294967295
    pub call: u32,
    /// 4..=4096. multiple of four
    pub tile: i32,
    /// 1..=4294967295. device cycles
    pub limit: u64,
    pub orders: [u32; 12],
    /// read: u8 [71565312], at a multiple of 256
    pub inbox: Spot,
    /// written: half [rows / 4][up(groups, 2)], at a multiple of 16
    pub scores: Spot,
    /// read and written: u32 [1], at a multiple of 4. nonzero call number on missing peer, stop
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentLong {
    rows: i32,
    groups: i32,
    rank: i32,
    call: u32,
    tile: i32,
    limit: u64,
    orders: [u32; 12],
    inbox: u64,
    scores: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawLatentLong>() == 104 && std::mem::offset_of!(RawLatentLong, status) == 96);

impl LatentLong {
    pub const NAME: &'static str = "attention_latent_long";

    /// So many bytes `inbox` has; none if the numbers make no size.
    pub fn inbox_bytes() -> Option<u64> {
        bytes(8, &[whole(71565312)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, groups: i32) -> Option<u64> {
        bytes(16, &[over(whole(rows), whole(4)), up(whole(groups), whole(2))])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 32..=1024)?;
        range("groups", &[self.groups], 131072..=524288)?;
        range("rank", &[self.rank], 0..=3)?;
        range("call", &[self.call], 1..=4294967295)?;
        range("tile", &[self.tile], 4..=4096)?;
        range("limit", &[self.limit], 1..=4294967295)?;
        self.inbox.takes("inbox", Self::inbox_bytes(), 256)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.groups), 16)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "inbox", self.inbox.first(Self::inbox_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes(self.rows, self.groups))),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentLong> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentLong {
            rows: self.rows,
            groups: self.groups,
            rank: self.rank,
            call: self.call,
            tile: self.tile,
            limit: self.limit,
            orders: self.orders,
            inbox: ground.address(self.inbox)?,
            scores: ground.address(self.scores)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_long)(&raw, queue) }, of.why)
    }
}

/// Grouped FP16 prompt product with ordered FP32 sums
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentCut {
    /// 1..=4092
    pub rows: i32,
    /// 8..=15360. multiple of eight
    pub inner: i32,
    /// 8..=8192. multiple of eight
    pub columns: i32,
    /// 1..=2
    pub groups: i32,
    /// 0..=3
    pub tile: i32,
    /// read: half [rows][groups][inner], at a multiple of 16
    pub input: Spot,
    /// read: half [inner][groups][columns], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][groups][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentCut {
    rows: i32,
    inner: i32,
    columns: i32,
    groups: i32,
    tile: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentCut>() == 48 && std::mem::offset_of!(RawLatentCut, output) == 40);

impl LatentCut {
    pub const NAME: &'static str = "attention_latent_cut";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, groups: i32, inner: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(groups), whole(inner)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(inner: i32, groups: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(inner), whole(groups), whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, groups: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(groups), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("inner", &[self.inner], 8..=15360)?;
        range("columns", &[self.columns], 8..=8192)?;
        range("groups", &[self.groups], 1..=2)?;
        range("tile", &[self.tile], 0..=3)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.groups, self.inner), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.inner, self.groups, self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.groups, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.groups, self.inner))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.inner, self.groups, self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.groups, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentCut> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentCut {
            rows: self.rows,
            inner: self.inner,
            columns: self.columns,
            groups: self.groups,
            tile: self.tile,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_cut)(&raw, queue) }, of.why)
    }
}

/// Layer 20, best 2048 blocks of eight including the newest
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentBlocks {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=1048576
    pub stride: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: half [rows][stride], at a multiple of 16
    pub scores: Spot,
    /// written: i32 [rows][2048], at a multiple of 4
    pub blocks: Spot,
    /// work space: u16 [rows][up(groups, 8) / 8], at a multiple of 16
    pub peaks: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentBlocks {
    rows: i32,
    groups: i32,
    stride: i32,
    positions: u64,
    valid: u64,
    scores: u64,
    blocks: u64,
    peaks: u64,
}
const _: () = assert!(size_of::<RawLatentBlocks>() == 56 && std::mem::offset_of!(RawLatentBlocks, peaks) == 48);

impl LatentBlocks {
    pub const NAME: &'static str = "attention_latent_blocks";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, stride: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(stride)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `peaks` has; none if the numbers make no size.
    pub fn peaks_bytes(rows: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(up(whole(groups), whole(8)), whole(8))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("stride", &[self.stride], 1..=1048576)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.stride), 16)?;
        self.blocks.takes("blocks", Self::blocks_bytes(self.rows), 4)?;
        self.peaks.takes("peaks", Self::peaks_bytes(self.rows, self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows, self.stride))),
            (Use::Out, "blocks", self.blocks.first(Self::blocks_bytes(self.rows))),
            (Use::Work, "peaks", self.peaks.first(Self::peaks_bytes(self.rows, self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentBlocks> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentBlocks {
            rows: self.rows,
            groups: self.groups,
            stride: self.stride,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            scores: ground.address(self.scores)?,
            blocks: ground.address(self.blocks)?,
            peaks: ground.address(self.peaks)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_blocks)(&raw, queue) }, of.why)
    }
}

/// Best 512 groups within the layer 20 blocks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentRefine {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=1048576
    pub stride: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: half [rows][stride], at a multiple of 16
    pub scores: Spot,
    /// read: i32 [rows][2048], at a multiple of 4
    pub blocks: Spot,
    /// written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
    /// read and written: u32 [1], at a multiple of 4. set first fault on an invalid shortlist index
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentRefine {
    rows: i32,
    groups: i32,
    stride: i32,
    positions: u64,
    valid: u64,
    scores: u64,
    blocks: u64,
    chosen: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawLatentRefine>() == 64 && std::mem::offset_of!(RawLatentRefine, status) == 56);

impl LatentRefine {
    pub const NAME: &'static str = "attention_latent_refine";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, stride: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(stride)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("stride", &[self.stride], 1..=1048576)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.stride), 16)?;
        self.blocks.takes("blocks", Self::blocks_bytes(self.rows), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows, self.stride))),
            (Use::In, "blocks", self.blocks.first(Self::blocks_bytes(self.rows))),
            (Use::Out, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentRefine> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentRefine {
            rows: self.rows,
            groups: self.groups,
            stride: self.stride,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            scores: ground.address(self.scores)?,
            blocks: ground.address(self.blocks)?,
            chosen: ground.address(self.chosen)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_refine)(&raw, queue) }, of.why)
    }
}

/// Round a dense input through E4M3 with one scale per 32
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentFp8 {
    /// 1..=4092
    pub rows: i32,
    /// 32..=15360. multiple of 32
    pub columns: i32,
    /// read: half [rows][columns], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentFp8 {
    rows: i32,
    columns: i32,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentFp8>() == 24 && std::mem::offset_of!(RawLatentFp8, output) == 16);

impl LatentFp8 {
    pub const NAME: &'static str = "attention_latent_fp8";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("columns", &[self.columns], 32..=15360)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentFp8> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentFp8 {
            rows: self.rows,
            columns: self.columns,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_fp8)(&raw, queue) }, of.why)
    }
}

/// Normalize, rotate last 64, round in groups of 32 to E4M3
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentWindow32 {
    /// 1..=4092
    pub rows: i32,
    /// read: half [rows][512], at a multiple of 16
    pub input: Spot,
    /// read: f32 [512], at a multiple of 4
    pub weight: Spot,
    /// read: f32 [rows][64], at a multiple of 4
    pub angles: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentWindow32 {
    rows: i32,
    input: u64,
    weight: u64,
    angles: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentWindow32>() == 40 && std::mem::offset_of!(RawLatentWindow32, output) == 32);

impl LatentWindow32 {
    pub const NAME: &'static str = "attention_latent_window32";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 4)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentWindow32> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentWindow32 {
            rows: self.rows,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            angles: ground.address(self.angles)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_window32)(&raw, queue) }, of.why)
    }
}

/// Sink softmax, multiply by the same keys, inverse turn and FP8 rounding by 32
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentValues32 {
    /// 1..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [rows][64], at a multiple of 4
    pub angles: Spot,
    /// read: half [256][512], at a multiple of 16
    pub ring: Spot,
    /// read: half [rows][512], at a multiple of 16
    pub window: Spot,
    /// read: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
    /// read: u8 [groups][288], at a multiple of 16
    pub cache: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// read: f32 [rows][16][640], at a multiple of 4
    pub scores: Spot,
    /// written: half [rows][16][512], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentValues32 {
    rows: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    angles: u64,
    ring: u64,
    window: u64,
    chosen: u64,
    cache: u64,
    sink: u64,
    scores: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentValues32>() == 96 && std::mem::offset_of!(RawLatentValues32, output) == 88);

impl LatentValues32 {
    pub const NAME: &'static str = "attention_latent_values32";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `window` has; none if the numbers make no size.
    pub fn window_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(288)])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(16), whole(640)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        self.window.takes("window", Self::window_bytes(self.rows), 16)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::In, "ring", self.ring.first(Self::ring_bytes())),
            (Use::In, "window", self.window.first(Self::window_bytes(self.rows))),
            (Use::In, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups))),
            (Use::In, "sink", self.sink.first(Self::sink_bytes())),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentValues32> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentValues32 {
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            ring: ground.address(self.ring)?,
            window: ground.address(self.window)?,
            chosen: ground.address(self.chosen)?,
            cache: ground.address(self.cache)?,
            sink: ground.address(self.sink)?,
            scores: ground.address(self.scores)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_values32)(&raw, queue) }, of.why)
    }
}

/// Rotated queries and FP8-rounded window keys, TP4
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Latent {
    /// 1..=4092
    pub rows: i32,
    /// 1..=30000000
    pub span: i32,
    /// 0..=1
    pub indexed: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: u8 [span], at a multiple of 16. F qa[1280,5120], B qnorm[1280], F qb[8192,1280], F kv[512,5120], B knorm[512]
    pub matrix: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// written: half [rows][1280], at a multiple of 16. RMS(Wqa*x), also for index queries
    pub low: Spot,
    /// written: half [rows][16][512], at a multiple of 16. rotate Wqb*low
    pub query: Spot,
    /// written: half [rows][512], at a multiple of 16. rotate RMS(Wkv*x), then FP8
    pub window: Spot,
}

#[repr(C)]
pub(crate) struct RawLatent {
    rows: i32,
    span: i32,
    indexed: i32,
    meta: u64,
    matrix: u64,
    hidden: u64,
    low: u64,
    query: u64,
    window: u64,
}
const _: () = assert!(size_of::<RawLatent>() == 64 && std::mem::offset_of!(RawLatent, window) == 56);

impl Latent {
    pub const NAME: &'static str = "attention_latent";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(512)])
    }

    /// So many bytes `window` has; none if the numbers make no size.
    pub fn window_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("span", &[self.span], 1..=30000000)?;
        range("indexed", &[self.indexed], 0..=1)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.low.takes("low", Self::low_bytes(self.rows), 16)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.window.takes("window", Self::window_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span))),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::Out, "low", self.low.first(Self::low_bytes(self.rows))),
            (Use::Out, "query", self.query.first(Self::query_bytes(self.rows))),
            (Use::Out, "window", self.window.first(Self::window_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatent> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatent {
            rows: self.rows,
            span: self.span,
            indexed: self.indexed,
            meta: ground.address(self.meta)?,
            matrix: ground.address(self.matrix)?,
            hidden: ground.address(self.hidden)?,
            low: ground.address(self.low)?,
            query: ground.address(self.query)?,
            window: ground.address(self.window)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent)(&raw, queue) }, of.why)
    }
}

/// Append complete groups only, with rollback by absolute position
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Compress {
    /// 1..=4092
    pub rows: i32,
    /// 1..=12000000
    pub span: i32,
    /// 1..=2
    pub ratio: i32,
    /// 1..=1048576
    pub groups: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: u8 [span], at a multiple of 16. B kv[512,5120], if pairs B gate[512,5120], B norm[512], B wk[128,512], B k_norm[128]
    pub matrix: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// work space: f32 [rows][1024], at a multiple of 4
    pub temp: Spot,
    /// read and written: f32 [256][2][512], at a multiple of 4; may be missing. raw kv,gate at even position p%256 for pairs
    pub tails: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16
    pub cache: Spot,
}

#[repr(C)]
pub(crate) struct RawCompress {
    rows: i32,
    span: i32,
    ratio: i32,
    groups: i32,
    meta: u64,
    matrix: u64,
    hidden: u64,
    temp: u64,
    tails: u64,
    cache: u64,
}
const _: () = assert!(size_of::<RawCompress>() == 64 && std::mem::offset_of!(RawCompress, cache) == 56);

impl Compress {
    pub const NAME: &'static str = "attention_compress";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `temp` has; none if the numbers make no size.
    pub fn temp_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1024)])
    }

    /// So many bytes `tails` has; none if the numbers make no size.
    pub fn tails_bytes() -> Option<u64> {
        bytes(32, &[whole(256), whole(2), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("span", &[self.span], 1..=12000000)?;
        range("ratio", &[self.ratio], 1..=2)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.temp.takes("temp", Self::temp_bytes(self.rows), 4)?;
        self.tails.map_or(Ok(()), |spot| spot.takes("tails", Self::tails_bytes(), 4))?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span)))),
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Work, "temp", self.temp.first(Self::temp_bytes(self.rows)))),
            self.tails.map(|spot| (Use::InOut, "tails", spot.first(Self::tails_bytes()))),
            Some((Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.groups)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawCompress> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawCompress {
            rows: self.rows,
            span: self.span,
            ratio: self.ratio,
            groups: self.groups,
            meta: ground.address(self.meta)?,
            matrix: ground.address(self.matrix)?,
            hidden: ground.address(self.hidden)?,
            temp: ground.address(self.temp)?,
            tails: self.tails.map_or(Ok(0), |spot| ground.address(spot))?,
            cache: ground.address(self.cache)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.compress)(&raw, queue) }, of.why)
    }
}

/// Score complete groups and keep best 512 in position order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Select {
    /// 1..=4092
    pub rows: i32,
    /// 1..=6000000
    pub span: i32,
    /// 1..=2
    pub ratio: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 0..=2. 0 pair, 1 make candidates, 2 filter by them
    pub level: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: u8 [span], at a multiple of 16. F qb[4096,1280], B weights[32,5120]
    pub matrix: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [rows][1280], at a multiple of 16
    pub low: Spot,
    /// read: u8 [groups][356], at a multiple of 16
    pub cache: Spot,
    /// read and written: i32 [rows][2048], at a multiple of 4; may be missing
    pub blocks: Option<Spot>,
    /// written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
    /// work space: f32 [rows][8192], at a multiple of 4
    pub temp: Spot,
}

#[repr(C)]
pub(crate) struct RawSelect {
    rows: i32,
    span: i32,
    ratio: i32,
    groups: i32,
    level: i32,
    meta: u64,
    matrix: u64,
    hidden: u64,
    low: u64,
    cache: u64,
    blocks: u64,
    chosen: u64,
    temp: u64,
}
const _: () = assert!(size_of::<RawSelect>() == 88 && std::mem::offset_of!(RawSelect, temp) == 80);

impl Select {
    pub const NAME: &'static str = "attention_select";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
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

    /// So many bytes `temp` has; none if the numbers make no size.
    pub fn temp_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8192)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("span", &[self.span], 1..=6000000)?;
        range("ratio", &[self.ratio], 1..=2)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("level", &[self.level], 0..=2)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.low.takes("low", Self::low_bytes(self.rows), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.blocks.map_or(Ok(()), |spot| spot.takes("blocks", Self::blocks_bytes(self.rows), 4))?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        self.temp.takes("temp", Self::temp_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span)))),
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "low", self.low.first(Self::low_bytes(self.rows)))),
            Some((Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups)))),
            self.blocks.map(|spot| (Use::InOut, "blocks", spot.first(Self::blocks_bytes(self.rows)))),
            Some((Use::Out, "chosen", self.chosen.first(Self::chosen_bytes(self.rows)))),
            Some((Use::Work, "temp", self.temp.first(Self::temp_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSelect> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSelect {
            rows: self.rows,
            span: self.span,
            ratio: self.ratio,
            groups: self.groups,
            level: self.level,
            meta: ground.address(self.meta)?,
            matrix: ground.address(self.matrix)?,
            hidden: ground.address(self.hidden)?,
            low: ground.address(self.low)?,
            cache: ground.address(self.cache)?,
            blocks: self.blocks.map_or(Ok(0), |spot| ground.address(spot))?,
            chosen: ground.address(self.chosen)?,
            temp: ground.address(self.temp)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.select)(&raw, queue) }, of.why)
    }
}

/// Sparse sink attention, inverse rotation and grouped output
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attend {
    /// 1..=4092
    pub rows: i32,
    /// 1..=30000000
    pub span: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 0..=1
    pub draft: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: u8 [span], at a multiple of 16. f32 sink[16], F oa[2048,4096], F ob[5120,2048]
    pub matrix: Spot,
    /// read: half [rows][16][512], at a multiple of 16
    pub query: Spot,
    /// read: half [rows][512], at a multiple of 16
    pub window: Spot,
    /// read and written: half [256][512], at a multiple of 16
    pub ring: Spot,
    /// read: u8 [groups][356], at a multiple of 16; may be missing
    pub cache: Option<Spot>,
    /// read: i32 [rows][512], at a multiple of 4; may be missing
    pub chosen: Option<Spot>,
    /// work space: f32 [rows][8192 + 2048], at a multiple of 4
    pub temp: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub partial: Spot,
}

#[repr(C)]
pub(crate) struct RawAttend {
    rows: i32,
    span: i32,
    groups: i32,
    draft: i32,
    meta: u64,
    matrix: u64,
    query: u64,
    window: u64,
    ring: u64,
    cache: u64,
    chosen: u64,
    temp: u64,
    partial: u64,
}
const _: () = assert!(size_of::<RawAttend>() == 88 && std::mem::offset_of!(RawAttend, partial) == 80);

impl Attend {
    pub const NAME: &'static str = "attention_attend";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(512)])
    }

    /// So many bytes `window` has; none if the numbers make no size.
    pub fn window_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `temp` has; none if the numbers make no size.
    pub fn temp_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(whole(8192), whole(2048))])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("span", &[self.span], 1..=30000000)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("draft", &[self.draft], 0..=1)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.window.takes("window", Self::window_bytes(self.rows), 16)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        self.cache.map_or(Ok(()), |spot| spot.takes("cache", Self::cache_bytes(self.groups), 16))?;
        self.chosen.map_or(Ok(()), |spot| spot.takes("chosen", Self::chosen_bytes(self.rows), 4))?;
        self.temp.takes("temp", Self::temp_bytes(self.rows), 4)?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span)))),
            Some((Use::In, "query", self.query.first(Self::query_bytes(self.rows)))),
            Some((Use::In, "window", self.window.first(Self::window_bytes(self.rows)))),
            Some((Use::InOut, "ring", self.ring.first(Self::ring_bytes()))),
            self.cache.map(|spot| (Use::In, "cache", spot.first(Self::cache_bytes(self.groups)))),
            self.chosen.map(|spot| (Use::In, "chosen", spot.first(Self::chosen_bytes(self.rows)))),
            Some((Use::Work, "temp", self.temp.first(Self::temp_bytes(self.rows)))),
            Some((Use::Out, "partial", self.partial.first(Self::partial_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawAttend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawAttend {
            rows: self.rows,
            span: self.span,
            groups: self.groups,
            draft: self.draft,
            meta: ground.address(self.meta)?,
            matrix: ground.address(self.matrix)?,
            query: ground.address(self.query)?,
            window: ground.address(self.window)?,
            ring: ground.address(self.ring)?,
            cache: self.cache.map_or(Ok(0), |spot| ground.address(spot))?,
            chosen: self.chosen.map_or(Ok(0), |spot| ground.address(spot))?,
            temp: ground.address(self.temp)?,
            partial: ground.address(self.partial)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.attend)(&raw, queue) }, of.why)
    }
}

/// Native index projection into the four partitions of latent_ask
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentFrame {
    /// 1..=6
    pub rows: i32,
    /// 0..=4091
    pub first: i32,
    /// 1..=6000000
    pub span: i32,
    pub narrow: bool,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: u8 [span], at a multiple of 16
    pub matrix: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [rows][1280], at a multiple of 16
    pub low: Spot,
    /// written: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// written: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// written: half [4][6][8][128], at a multiple of 16
    pub query: Spot,
    /// written: half [4][6][8], at a multiple of 16
    pub weights: Spot,
    /// work space: f32 [6][8192], at a multiple of 4
    pub temp: Spot,
    /// written: u64 [4], at a multiple of 8
    pub stats: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentFrame {
    rows: i32,
    first: i32,
    span: i32,
    narrow: i32,
    meta: u64,
    matrix: u64,
    hidden: u64,
    low: u64,
    positions: u64,
    valid: u64,
    query: u64,
    weights: u64,
    temp: u64,
    stats: u64,
}
const _: () = assert!(size_of::<RawLatentFrame>() == 96 && std::mem::offset_of!(RawLatentFrame, stats) == 88);

impl LatentFrame {
    pub const NAME: &'static str = "attention_latent_frame";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(6), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(6), whole(8)])
    }

    /// So many bytes `temp` has; none if the numbers make no size.
    pub fn temp_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(8192)])
    }

    /// So many bytes `stats` has; none if the numbers make no size.
    pub fn stats_bytes() -> Option<u64> {
        bytes(64, &[whole(4)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("first", &[self.first], 0..=4091)?;
        range("span", &[self.span], 1..=6000000)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.low.takes("low", Self::low_bytes(self.rows), 16)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(), 16)?;
        self.temp.takes("temp", Self::temp_bytes(), 4)?;
        self.stats.takes("stats", Self::stats_bytes(), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span))),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "low", self.low.first(Self::low_bytes(self.rows))),
            (Use::Out, "positions", self.positions.first(Self::positions_bytes())),
            (Use::Out, "valid", self.valid.first(Self::valid_bytes())),
            (Use::Out, "query", self.query.first(Self::query_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes())),
            (Use::Work, "temp", self.temp.first(Self::temp_bytes())),
            (Use::Out, "stats", self.stats.first(Self::stats_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentFrame> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentFrame {
            rows: self.rows,
            first: self.first,
            span: self.span,
            narrow: i32::from(self.narrow),
            meta: ground.address(self.meta)?,
            matrix: ground.address(self.matrix)?,
            hidden: ground.address(self.hidden)?,
            low: ground.address(self.low)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
            temp: ground.address(self.temp)?,
            stats: ground.address(self.stats)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_frame)(&raw, queue) }, of.why)
    }
}

/// Score four local head partitions over interleaved keys
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentScan {
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// 1..=1048576
    pub capacity: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: half [4][6][8][128], at a multiple of 16
    pub query: Spot,
    /// read: half [4][6][8], at a multiple of 16
    pub weights: Spot,
    /// read: u8 [capacity][356], at a multiple of 16
    pub cache: Spot,
    /// read: i32 [6][2048], at a multiple of 4; may be missing
    pub blocks: Option<Spot>,
    /// written: u16 [4][6][up(groups, 512)], at a multiple of 16
    pub parts: Spot,
    /// written: i32 [4][12294], at a multiple of 4
    pub counts: Spot,
    /// read and written: u64 [4], at a multiple of 8
    pub stats: Spot,
    /// written: u8 [196704], at a multiple of 16
    pub mail: Spot,
    /// read and written: u32 [1], at a multiple of 4. set first fault on an invalid shortlist index
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentScan {
    groups: i32,
    ratio: i32,
    capacity: i32,
    positions: u64,
    valid: u64,
    query: u64,
    weights: u64,
    cache: u64,
    blocks: u64,
    parts: u64,
    counts: u64,
    stats: u64,
    mail: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawLatentScan>() == 104 && std::mem::offset_of!(RawLatentScan, status) == 96);

impl LatentScan {
    pub const NAME: &'static str = "attention_latent_scan";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(6), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(6), whole(8)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(capacity: i32) -> Option<u64> {
        bytes(8, &[whole(capacity), whole(356)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(2048)])
    }

    /// So many bytes `parts` has; none if the numbers make no size.
    pub fn parts_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(12294)])
    }

    /// So many bytes `stats` has; none if the numbers make no size.
    pub fn stats_bytes() -> Option<u64> {
        bytes(64, &[whole(4)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        range("capacity", &[self.capacity], 1..=1048576)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.capacity), 16)?;
        self.blocks.map_or(Ok(()), |spot| spot.takes("blocks", Self::blocks_bytes(), 4))?;
        self.parts.takes("parts", Self::parts_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.stats.takes("stats", Self::stats_bytes(), 8)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::In, "query", self.query.first(Self::query_bytes()))),
            Some((Use::In, "weights", self.weights.first(Self::weights_bytes()))),
            Some((Use::In, "cache", self.cache.first(Self::cache_bytes(self.capacity)))),
            self.blocks.map(|spot| (Use::In, "blocks", spot.first(Self::blocks_bytes()))),
            Some((Use::Out, "parts", self.parts.first(Self::parts_bytes(self.groups)))),
            Some((Use::Out, "counts", self.counts.first(Self::counts_bytes()))),
            Some((Use::InOut, "stats", self.stats.first(Self::stats_bytes()))),
            Some((Use::Out, "mail", self.mail.first(Self::mail_bytes()))),
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentScan> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentScan {
            groups: self.groups,
            ratio: self.ratio,
            capacity: self.capacity,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
            cache: ground.address(self.cache)?,
            blocks: self.blocks.map_or(Ok(0), |spot| ground.address(spot))?,
            parts: ground.address(self.parts)?,
            counts: ground.address(self.counts)?,
            stats: ground.address(self.stats)?,
            mail: ground.address(self.mail)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_scan)(&raw, queue) }, of.why)
    }
}

/// OWN6 rank-ordered half scores and per-quarter histograms
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentSum {
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: u16 [4][6][up(groups, 512)], at a multiple of 16
    pub parts: Spot,
    /// read and written: i32 [4][12294], at a multiple of 4
    pub counts: Spot,
    /// written: u16 [4][6][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
    /// written: half [6][up(groups, 512)], at a multiple of 16; may be missing
    pub scores: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawLatentSum {
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    parts: u64,
    counts: u64,
    sums: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawLatentSum>() == 56 && std::mem::offset_of!(RawLatentSum, scores) == 48);

impl LatentSum {
    pub const NAME: &'static str = "attention_latent_sum";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `parts` has; none if the numbers make no size.
    pub fn parts_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(12294)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.parts.takes("parts", Self::parts_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        self.scores.map_or(Ok(()), |spot| spot.takes("scores", Self::scores_bytes(self.groups), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::In, "parts", self.parts.first(Self::parts_bytes(self.groups)))),
            Some((Use::InOut, "counts", self.counts.first(Self::counts_bytes()))),
            Some((Use::Out, "sums", self.sums.first(Self::sums_bytes(self.groups)))),
            self.scores.map(|spot| (Use::Out, "scores", spot.first(Self::scores_bytes(self.groups)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentSum> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentSum {
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            parts: ground.address(self.parts)?,
            counts: ground.address(self.counts)?,
            sums: ground.address(self.sums)?,
            scores: self.scores.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_sum)(&raw, queue) }, of.why)
    }
}

/// Post scores into the inbox of latent_best on this card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPost {
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: u16 [4][6][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
    /// read and written: i32 [4][12294], at a multiple of 4
    pub counts: Spot,
    /// read and written: u8 [196704], at a multiple of 16
    pub mail: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPost {
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    sums: u64,
    counts: u64,
    mail: u64,
}
const _: () = assert!(size_of::<RawLatentPost>() == 48 && std::mem::offset_of!(RawLatentPost, mail) == 40);

impl LatentPost {
    pub const NAME: &'static str = "attention_latent_post";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(12294)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(8, &[whole(196704)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::In, "sums", self.sums.first(Self::sums_bytes(self.groups))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPost> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPost {
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            sums: ground.address(self.sums)?,
            counts: ground.address(self.counts)?,
            mail: ground.address(self.mail)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_post)(&raw, queue) }, of.why)
    }
}

/// Restore absolute group ids from layer 20 blocks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentRemap {
    /// 1..=6
    pub rows: i32,
    /// read: i32 [rows][2048], at a multiple of 4
    pub blocks: Spot,
    /// read and written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentRemap {
    rows: i32,
    blocks: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawLatentRemap>() == 24 && std::mem::offset_of!(RawLatentRemap, chosen) == 16);

impl LatentRemap {
    pub const NAME: &'static str = "attention_latent_remap";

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
        range("rows", &[self.rows], 1..=6)?;
        self.blocks.takes("blocks", Self::blocks_bytes(self.rows), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "blocks", self.blocks.first(Self::blocks_bytes(self.rows))),
            (Use::InOut, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentRemap> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentRemap {
            rows: self.rows,
            blocks: ground.address(self.blocks)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_remap)(&raw, queue) }, of.why)
    }
}

/// Interleaved index, window and compressed keys, six rows through inverse rotation and FP8
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentMixed {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// read: half [6][16][512], at a multiple of 16
    pub query: Spot,
    /// read: half [6][512], at a multiple of 16
    pub raw: Spot,
    /// read: f32 [512], at a multiple of 4
    pub norm: Spot,
    /// read and written: half [256][512], at a multiple of 16
    pub ring: Spot,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// read: f32 [6][64], at a multiple of 4
    pub angles: Spot,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: i32 [6][512], at a multiple of 4. absolute ids in cache, -1 for unused
    pub chosen: Spot,
    /// read: u8 [groups][356], at a multiple of 16
    pub cache: Spot,
    /// read and written: u32 [6][16][640], at a multiple of 4. all bits set before and after
    pub scores: Spot,
    /// read and written: u32 [6][2][4], at a multiple of 4. zero before and after
    pub taken: Spot,
    /// read and written: half [7][512], at a multiple of 16. last row always zero
    pub made: Spot,
    /// written: half [6][16][512], at a multiple of 16
    pub output: Spot,
    /// 0..=6
    pub late: i32,
    /// read: f32 [6][80][32], at a multiple of 16; may be missing
    pub sums: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing
    pub half: Option<Spot>,
    /// written: f32 [late][4], at a multiple of 16; may be missing
    pub pre: Option<Spot>,
    /// written: f32 [late][20], at a multiple of 16; may be missing
    pub mix: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawLatentMixed {
    status: u64,
    query: u64,
    raw: u64,
    norm: u64,
    ring: u64,
    positions: u64,
    valid: u64,
    sink: u64,
    angles: u64,
    groups: i32,
    ratio: i32,
    chosen: u64,
    cache: u64,
    scores: u64,
    taken: u64,
    made: u64,
    output: u64,
    late: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawLatentMixed>() == 168 && std::mem::offset_of!(RawLatentMixed, mix) == 160);

impl LatentMixed {
    pub const NAME: &'static str = "attention_latent_mixed";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(16), whole(512)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(512)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(16), whole(640)])
    }

    /// So many bytes `taken` has; none if the numbers make no size.
    pub fn taken_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(2), whole(4)])
    }

    /// So many bytes `made` has; none if the numbers make no size.
    pub fn made_bytes() -> Option<u64> {
        bytes(16, &[whole(7), whole(512)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(16), whole(512)])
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
    pub fn pre_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.angles.takes("angles", Self::angles_bytes(), 4)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.chosen.takes("chosen", Self::chosen_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.scores.takes("scores", Self::scores_bytes(), 4)?;
        self.taken.takes("taken", Self::taken_bytes(), 4)?;
        self.made.takes("made", Self::made_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        range("late", &[self.late], 0..=6)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(), 16))?;
        self.half.map_or(Ok(()), |spot| spot.takes("half", Self::half_bytes(), 256))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.late), 16))?;
        self.mix.map_or(Ok(()), |spot| spot.takes("mix", Self::mix_bytes(self.late), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "query", self.query.first(Self::query_bytes()))),
            Some((Use::In, "raw", self.raw.first(Self::raw_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::InOut, "ring", self.ring.first(Self::ring_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::In, "sink", self.sink.first(Self::sink_bytes()))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes()))),
            Some((Use::In, "chosen", self.chosen.first(Self::chosen_bytes()))),
            Some((Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups)))),
            Some((Use::InOut, "scores", self.scores.first(Self::scores_bytes()))),
            Some((Use::InOut, "taken", self.taken.first(Self::taken_bytes()))),
            Some((Use::InOut, "made", self.made.first(Self::made_bytes()))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes()))),
            self.sums.map(|spot| (Use::In, "sums", spot.first(Self::sums_bytes()))),
            self.half.map(|spot| (Use::In, "half", spot.first(Self::half_bytes()))),
            self.pre.map(|spot| (Use::Out, "pre", spot.first(Self::pre_bytes(self.late)))),
            self.mix.map(|spot| (Use::Out, "mix", spot.first(Self::mix_bytes(self.late)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentMixed> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentMixed {
            status: ground.address(self.status)?,
            query: ground.address(self.query)?,
            raw: ground.address(self.raw)?,
            norm: ground.address(self.norm)?,
            ring: ground.address(self.ring)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            sink: ground.address(self.sink)?,
            angles: ground.address(self.angles)?,
            groups: self.groups,
            ratio: self.ratio,
            chosen: ground.address(self.chosen)?,
            cache: ground.address(self.cache)?,
            scores: ground.address(self.scores)?,
            taken: ground.address(self.taken)?,
            made: ground.address(self.made)?,
            output: ground.address(self.output)?,
            late: self.late,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            half: self.half.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: self.mix.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_mixed)(&raw, queue) }, of.why)
    }
}

/// Interleaved index, window and compressed keys, up to eight rows of up to four chats in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightMixed {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// 0..=6
    pub counts: [i32; 4],
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: half [rows][16][512], at a multiple of 16
    pub query: Spot,
    /// read: half [rows][512], at a multiple of 16
    pub raw: Spot,
    /// read: f32 [512], at a multiple of 16
    pub norm: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// read: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
    /// read and written: half [256][512], at a multiple of 16
    pub ring0: Spot,
    /// read and written: half [256][512], at a multiple of 16; may be missing
    pub ring1: Option<Spot>,
    /// read and written: half [256][512], at a multiple of 16; may be missing
    pub ring2: Option<Spot>,
    /// read and written: half [256][512], at a multiple of 16; may be missing
    pub ring3: Option<Spot>,
    /// read: u64 [6], at a multiple of 8
    pub positions0: Spot,
    /// read: u64 [6], at a multiple of 8; may be missing
    pub positions1: Option<Spot>,
    /// read: u64 [6], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// read: u64 [6], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// read: u8 [6], at a multiple of 16
    pub valid0: Spot,
    /// read: u8 [6], at a multiple of 16; may be missing
    pub valid1: Option<Spot>,
    /// read: u8 [6], at a multiple of 16; may be missing
    pub valid2: Option<Spot>,
    /// read: u8 [6], at a multiple of 16; may be missing
    pub valid3: Option<Spot>,
    /// read: f32 [6][64], at a multiple of 16
    pub angles0: Spot,
    /// read: f32 [6][64], at a multiple of 16; may be missing
    pub angles1: Option<Spot>,
    /// read: f32 [6][64], at a multiple of 16; may be missing
    pub angles2: Option<Spot>,
    /// read: f32 [6][64], at a multiple of 16; may be missing
    pub angles3: Option<Spot>,
    /// read: u8 [groups][356], at a multiple of 4
    pub cache0: Spot,
    /// read: u8 [groups][356], at a multiple of 4; may be missing
    pub cache1: Option<Spot>,
    /// read: u8 [groups][356], at a multiple of 4; may be missing
    pub cache2: Option<Spot>,
    /// read: u8 [groups][356], at a multiple of 4; may be missing
    pub cache3: Option<Spot>,
    /// read and written: u32 [8][16][640], at a multiple of 16
    pub scores: Spot,
    /// read and written: u32 [8][2][4], at a multiple of 4
    pub taken: Spot,
    /// read: half [512], at a multiple of 16
    pub zero: Spot,
    /// written: half [8][16][512], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawEightMixed {
    status: u64,
    rows: i32,
    counts: [i32; 4],
    groups: i32,
    ratio: i32,
    query: u64,
    raw: u64,
    norm: u64,
    sink: u64,
    chosen: u64,
    ring0: u64,
    ring1: u64,
    ring2: u64,
    ring3: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    valid0: u64,
    valid1: u64,
    valid2: u64,
    valid3: u64,
    angles0: u64,
    angles1: u64,
    angles2: u64,
    angles3: u64,
    cache0: u64,
    cache1: u64,
    cache2: u64,
    cache3: u64,
    scores: u64,
    taken: u64,
    zero: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawEightMixed>() == 272 && std::mem::offset_of!(RawEightMixed, output) == 264);

impl EightMixed {
    pub const NAME: &'static str = "attention_eight_mixed";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(512)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `ring0` has; none if the numbers make no size.
    pub fn ring0_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `ring1` has; none if the numbers make no size.
    pub fn ring1_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `ring2` has; none if the numbers make no size.
    pub fn ring2_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `ring3` has; none if the numbers make no size.
    pub fn ring3_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `positions2` has; none if the numbers make no size.
    pub fn positions2_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `positions3` has; none if the numbers make no size.
    pub fn positions3_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid0` has; none if the numbers make no size.
    pub fn valid0_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `valid1` has; none if the numbers make no size.
    pub fn valid1_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `valid2` has; none if the numbers make no size.
    pub fn valid2_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `valid3` has; none if the numbers make no size.
    pub fn valid3_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `angles0` has; none if the numbers make no size.
    pub fn angles0_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `angles1` has; none if the numbers make no size.
    pub fn angles1_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `angles2` has; none if the numbers make no size.
    pub fn angles2_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `angles3` has; none if the numbers make no size.
    pub fn angles3_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `cache0` has; none if the numbers make no size.
    pub fn cache0_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `cache1` has; none if the numbers make no size.
    pub fn cache1_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `cache2` has; none if the numbers make no size.
    pub fn cache2_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `cache3` has; none if the numbers make no size.
    pub fn cache3_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(16), whole(640)])
    }

    /// So many bytes `taken` has; none if the numbers make no size.
    pub fn taken_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(2), whole(4)])
    }

    /// So many bytes `zero` has; none if the numbers make no size.
    pub fn zero_bytes() -> Option<u64> {
        bytes(16, &[whole(512)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(16), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        range("counts", &self.counts, 0..=6)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.rows), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        self.ring0.takes("ring0", Self::ring0_bytes(), 16)?;
        self.ring1.map_or(Ok(()), |spot| spot.takes("ring1", Self::ring1_bytes(), 16))?;
        self.ring2.map_or(Ok(()), |spot| spot.takes("ring2", Self::ring2_bytes(), 16))?;
        self.ring3.map_or(Ok(()), |spot| spot.takes("ring3", Self::ring3_bytes(), 16))?;
        self.positions0.takes("positions0", Self::positions0_bytes(), 8)?;
        self.positions1.map_or(Ok(()), |spot| spot.takes("positions1", Self::positions1_bytes(), 8))?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(), 8))?;
        self.valid0.takes("valid0", Self::valid0_bytes(), 16)?;
        self.valid1.map_or(Ok(()), |spot| spot.takes("valid1", Self::valid1_bytes(), 16))?;
        self.valid2.map_or(Ok(()), |spot| spot.takes("valid2", Self::valid2_bytes(), 16))?;
        self.valid3.map_or(Ok(()), |spot| spot.takes("valid3", Self::valid3_bytes(), 16))?;
        self.angles0.takes("angles0", Self::angles0_bytes(), 16)?;
        self.angles1.map_or(Ok(()), |spot| spot.takes("angles1", Self::angles1_bytes(), 16))?;
        self.angles2.map_or(Ok(()), |spot| spot.takes("angles2", Self::angles2_bytes(), 16))?;
        self.angles3.map_or(Ok(()), |spot| spot.takes("angles3", Self::angles3_bytes(), 16))?;
        self.cache0.takes("cache0", Self::cache0_bytes(self.groups), 4)?;
        self.cache1.map_or(Ok(()), |spot| spot.takes("cache1", Self::cache1_bytes(self.groups), 4))?;
        self.cache2.map_or(Ok(()), |spot| spot.takes("cache2", Self::cache2_bytes(self.groups), 4))?;
        self.cache3.map_or(Ok(()), |spot| spot.takes("cache3", Self::cache3_bytes(self.groups), 4))?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.taken.takes("taken", Self::taken_bytes(), 4)?;
        self.zero.takes("zero", Self::zero_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "query", self.query.first(Self::query_bytes(self.rows)))),
            Some((Use::In, "raw", self.raw.first(Self::raw_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "sink", self.sink.first(Self::sink_bytes()))),
            Some((Use::In, "chosen", self.chosen.first(Self::chosen_bytes(self.rows)))),
            Some((Use::InOut, "ring0", self.ring0.first(Self::ring0_bytes()))),
            self.ring1.map(|spot| (Use::InOut, "ring1", spot.first(Self::ring1_bytes()))),
            self.ring2.map(|spot| (Use::InOut, "ring2", spot.first(Self::ring2_bytes()))),
            self.ring3.map(|spot| (Use::InOut, "ring3", spot.first(Self::ring3_bytes()))),
            Some((Use::In, "positions0", self.positions0.first(Self::positions0_bytes()))),
            self.positions1.map(|spot| (Use::In, "positions1", spot.first(Self::positions1_bytes()))),
            self.positions2.map(|spot| (Use::In, "positions2", spot.first(Self::positions2_bytes()))),
            self.positions3.map(|spot| (Use::In, "positions3", spot.first(Self::positions3_bytes()))),
            Some((Use::In, "valid0", self.valid0.first(Self::valid0_bytes()))),
            self.valid1.map(|spot| (Use::In, "valid1", spot.first(Self::valid1_bytes()))),
            self.valid2.map(|spot| (Use::In, "valid2", spot.first(Self::valid2_bytes()))),
            self.valid3.map(|spot| (Use::In, "valid3", spot.first(Self::valid3_bytes()))),
            Some((Use::In, "angles0", self.angles0.first(Self::angles0_bytes()))),
            self.angles1.map(|spot| (Use::In, "angles1", spot.first(Self::angles1_bytes()))),
            self.angles2.map(|spot| (Use::In, "angles2", spot.first(Self::angles2_bytes()))),
            self.angles3.map(|spot| (Use::In, "angles3", spot.first(Self::angles3_bytes()))),
            Some((Use::In, "cache0", self.cache0.first(Self::cache0_bytes(self.groups)))),
            self.cache1.map(|spot| (Use::In, "cache1", spot.first(Self::cache1_bytes(self.groups)))),
            self.cache2.map(|spot| (Use::In, "cache2", spot.first(Self::cache2_bytes(self.groups)))),
            self.cache3.map(|spot| (Use::In, "cache3", spot.first(Self::cache3_bytes(self.groups)))),
            Some((Use::InOut, "scores", self.scores.first(Self::scores_bytes()))),
            Some((Use::InOut, "taken", self.taken.first(Self::taken_bytes()))),
            Some((Use::In, "zero", self.zero.first(Self::zero_bytes()))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightMixed> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightMixed {
            status: ground.address(self.status)?,
            rows: self.rows,
            counts: self.counts,
            groups: self.groups,
            ratio: self.ratio,
            query: ground.address(self.query)?,
            raw: ground.address(self.raw)?,
            norm: ground.address(self.norm)?,
            sink: ground.address(self.sink)?,
            chosen: ground.address(self.chosen)?,
            ring0: ground.address(self.ring0)?,
            ring1: self.ring1.map_or(Ok(0), |spot| ground.address(spot))?,
            ring2: self.ring2.map_or(Ok(0), |spot| ground.address(spot))?,
            ring3: self.ring3.map_or(Ok(0), |spot| ground.address(spot))?,
            positions0: ground.address(self.positions0)?,
            positions1: self.positions1.map_or(Ok(0), |spot| ground.address(spot))?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            valid0: ground.address(self.valid0)?,
            valid1: self.valid1.map_or(Ok(0), |spot| ground.address(spot))?,
            valid2: self.valid2.map_or(Ok(0), |spot| ground.address(spot))?,
            valid3: self.valid3.map_or(Ok(0), |spot| ground.address(spot))?,
            angles0: ground.address(self.angles0)?,
            angles1: self.angles1.map_or(Ok(0), |spot| ground.address(spot))?,
            angles2: self.angles2.map_or(Ok(0), |spot| ground.address(spot))?,
            angles3: self.angles3.map_or(Ok(0), |spot| ground.address(spot))?,
            cache0: ground.address(self.cache0)?,
            cache1: self.cache1.map_or(Ok(0), |spot| ground.address(spot))?,
            cache2: self.cache2.map_or(Ok(0), |spot| ground.address(spot))?,
            cache3: self.cache3.map_or(Ok(0), |spot| ground.address(spot))?,
            scores: ground.address(self.scores)?,
            taken: ground.address(self.taken)?,
            zero: ground.address(self.zero)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_mixed)(&raw, queue) }, of.why)
    }
}

/// Window keys of layers 0 and 1, up to eight rows of up to four chats in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightNear {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// 0..=6
    pub counts: [i32; 4],
    /// read: half [rows][16][512], at a multiple of 16
    pub query: Spot,
    /// read: half [rows][512], at a multiple of 16
    pub raw: Spot,
    /// read: f32 [512], at a multiple of 16
    pub norm: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// read and written: half [256][512], at a multiple of 16
    pub ring0: Spot,
    /// read and written: half [256][512], at a multiple of 16; may be missing
    pub ring1: Option<Spot>,
    /// read and written: half [256][512], at a multiple of 16; may be missing
    pub ring2: Option<Spot>,
    /// read and written: half [256][512], at a multiple of 16; may be missing
    pub ring3: Option<Spot>,
    /// read: u64 [6], at a multiple of 8
    pub positions0: Spot,
    /// read: u64 [6], at a multiple of 8; may be missing
    pub positions1: Option<Spot>,
    /// read: u64 [6], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// read: u64 [6], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// read: u8 [6], at a multiple of 16
    pub valid0: Spot,
    /// read: u8 [6], at a multiple of 16; may be missing
    pub valid1: Option<Spot>,
    /// read: u8 [6], at a multiple of 16; may be missing
    pub valid2: Option<Spot>,
    /// read: u8 [6], at a multiple of 16; may be missing
    pub valid3: Option<Spot>,
    /// read: f32 [6][64], at a multiple of 16
    pub angles0: Spot,
    /// read: f32 [6][64], at a multiple of 16; may be missing
    pub angles1: Option<Spot>,
    /// read: f32 [6][64], at a multiple of 16; may be missing
    pub angles2: Option<Spot>,
    /// read: f32 [6][64], at a multiple of 16; may be missing
    pub angles3: Option<Spot>,
    /// written: half [8][16][512], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawEightNear {
    status: u64,
    rows: i32,
    counts: [i32; 4],
    query: u64,
    raw: u64,
    norm: u64,
    sink: u64,
    ring0: u64,
    ring1: u64,
    ring2: u64,
    ring3: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    valid0: u64,
    valid1: u64,
    valid2: u64,
    valid3: u64,
    angles0: u64,
    angles1: u64,
    angles2: u64,
    angles3: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawEightNear>() == 200 && std::mem::offset_of!(RawEightNear, output) == 192);

impl EightNear {
    pub const NAME: &'static str = "attention_eight_near";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(512)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `ring0` has; none if the numbers make no size.
    pub fn ring0_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `ring1` has; none if the numbers make no size.
    pub fn ring1_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `ring2` has; none if the numbers make no size.
    pub fn ring2_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `ring3` has; none if the numbers make no size.
    pub fn ring3_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `positions2` has; none if the numbers make no size.
    pub fn positions2_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `positions3` has; none if the numbers make no size.
    pub fn positions3_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid0` has; none if the numbers make no size.
    pub fn valid0_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `valid1` has; none if the numbers make no size.
    pub fn valid1_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `valid2` has; none if the numbers make no size.
    pub fn valid2_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `valid3` has; none if the numbers make no size.
    pub fn valid3_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `angles0` has; none if the numbers make no size.
    pub fn angles0_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `angles1` has; none if the numbers make no size.
    pub fn angles1_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `angles2` has; none if the numbers make no size.
    pub fn angles2_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `angles3` has; none if the numbers make no size.
    pub fn angles3_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(16), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        range("counts", &self.counts, 0..=6)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.raw.takes("raw", Self::raw_bytes(self.rows), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.ring0.takes("ring0", Self::ring0_bytes(), 16)?;
        self.ring1.map_or(Ok(()), |spot| spot.takes("ring1", Self::ring1_bytes(), 16))?;
        self.ring2.map_or(Ok(()), |spot| spot.takes("ring2", Self::ring2_bytes(), 16))?;
        self.ring3.map_or(Ok(()), |spot| spot.takes("ring3", Self::ring3_bytes(), 16))?;
        self.positions0.takes("positions0", Self::positions0_bytes(), 8)?;
        self.positions1.map_or(Ok(()), |spot| spot.takes("positions1", Self::positions1_bytes(), 8))?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(), 8))?;
        self.valid0.takes("valid0", Self::valid0_bytes(), 16)?;
        self.valid1.map_or(Ok(()), |spot| spot.takes("valid1", Self::valid1_bytes(), 16))?;
        self.valid2.map_or(Ok(()), |spot| spot.takes("valid2", Self::valid2_bytes(), 16))?;
        self.valid3.map_or(Ok(()), |spot| spot.takes("valid3", Self::valid3_bytes(), 16))?;
        self.angles0.takes("angles0", Self::angles0_bytes(), 16)?;
        self.angles1.map_or(Ok(()), |spot| spot.takes("angles1", Self::angles1_bytes(), 16))?;
        self.angles2.map_or(Ok(()), |spot| spot.takes("angles2", Self::angles2_bytes(), 16))?;
        self.angles3.map_or(Ok(()), |spot| spot.takes("angles3", Self::angles3_bytes(), 16))?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "query", self.query.first(Self::query_bytes(self.rows)))),
            Some((Use::In, "raw", self.raw.first(Self::raw_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "sink", self.sink.first(Self::sink_bytes()))),
            Some((Use::InOut, "ring0", self.ring0.first(Self::ring0_bytes()))),
            self.ring1.map(|spot| (Use::InOut, "ring1", spot.first(Self::ring1_bytes()))),
            self.ring2.map(|spot| (Use::InOut, "ring2", spot.first(Self::ring2_bytes()))),
            self.ring3.map(|spot| (Use::InOut, "ring3", spot.first(Self::ring3_bytes()))),
            Some((Use::In, "positions0", self.positions0.first(Self::positions0_bytes()))),
            self.positions1.map(|spot| (Use::In, "positions1", spot.first(Self::positions1_bytes()))),
            self.positions2.map(|spot| (Use::In, "positions2", spot.first(Self::positions2_bytes()))),
            self.positions3.map(|spot| (Use::In, "positions3", spot.first(Self::positions3_bytes()))),
            Some((Use::In, "valid0", self.valid0.first(Self::valid0_bytes()))),
            self.valid1.map(|spot| (Use::In, "valid1", spot.first(Self::valid1_bytes()))),
            self.valid2.map(|spot| (Use::In, "valid2", spot.first(Self::valid2_bytes()))),
            self.valid3.map(|spot| (Use::In, "valid3", spot.first(Self::valid3_bytes()))),
            Some((Use::In, "angles0", self.angles0.first(Self::angles0_bytes()))),
            self.angles1.map(|spot| (Use::In, "angles1", spot.first(Self::angles1_bytes()))),
            self.angles2.map(|spot| (Use::In, "angles2", spot.first(Self::angles2_bytes()))),
            self.angles3.map(|spot| (Use::In, "angles3", spot.first(Self::angles3_bytes()))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightNear> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightNear {
            status: ground.address(self.status)?,
            rows: self.rows,
            counts: self.counts,
            query: ground.address(self.query)?,
            raw: ground.address(self.raw)?,
            norm: ground.address(self.norm)?,
            sink: ground.address(self.sink)?,
            ring0: ground.address(self.ring0)?,
            ring1: self.ring1.map_or(Ok(0), |spot| ground.address(spot))?,
            ring2: self.ring2.map_or(Ok(0), |spot| ground.address(spot))?,
            ring3: self.ring3.map_or(Ok(0), |spot| ground.address(spot))?,
            positions0: ground.address(self.positions0)?,
            positions1: self.positions1.map_or(Ok(0), |spot| ground.address(spot))?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            valid0: ground.address(self.valid0)?,
            valid1: self.valid1.map_or(Ok(0), |spot| ground.address(spot))?,
            valid2: self.valid2.map_or(Ok(0), |spot| ground.address(spot))?,
            valid3: self.valid3.map_or(Ok(0), |spot| ground.address(spot))?,
            angles0: ground.address(self.angles0)?,
            angles1: self.angles1.map_or(Ok(0), |spot| ground.address(spot))?,
            angles2: self.angles2.map_or(Ok(0), |spot| ground.address(spot))?,
            angles3: self.angles3.map_or(Ok(0), |spot| ground.address(spot))?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_near)(&raw, queue) }, of.why)
    }
}

/// In one launch latent_mixed and both output products behind it, whose weights come while it reads
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentAttend {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// read: half [6][16][512], at a multiple of 16
    pub query: Spot,
    /// read: half [6][512], at a multiple of 16
    pub raw: Spot,
    /// read: f32 [512], at a multiple of 16
    pub norm: Spot,
    /// read and written: half [256][512], at a multiple of 16
    pub ring: Spot,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// read: f32 [6][64], at a multiple of 16
    pub angles: Spot,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: i32 [6][512], at a multiple of 4. absolute ids in cache, -1 for unused
    pub chosen: Spot,
    /// read: u8 [groups][356], at a multiple of 4
    pub cache: Spot,
    /// read and written: u32 [6][16][640], at a multiple of 16. all bits set before and after
    pub scores: Spot,
    /// read and written: u32 [6][2][4], at a multiple of 4. zero before and after
    pub taken: Spot,
    /// read and written: half [7][512], at a multiple of 16. last row always zero
    pub made: Spot,
    /// read: u8 [1024][2048], at a multiple of 16
    pub codes0: Spot,
    /// read: u32 [1024][128], at a multiple of 16
    pub high0: Spot,
    /// read: half [1024][128][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [1024][2048], at a multiple of 16
    pub codes1: Spot,
    /// read: u32 [1024][128], at a multiple of 16
    pub high1: Spot,
    /// read: half [1024][128][2], at a multiple of 16
    pub scale1: Spot,
    /// read: u8 [5120][1024], at a multiple of 16
    pub codes2: Spot,
    /// read: u32 [5120][64], at a multiple of 16
    pub high2: Spot,
    /// read: half [5120][64][2], at a multiple of 16
    pub scale2: Spot,
    /// read and written: u16 [6][8192], at a multiple of 16. the outputs of the reading and of the first product: all bits set before and after
    pub seen: Spot,
    /// read and written: u16 [6][2048], at a multiple of 16
    pub mid: Spot,
    /// read and written: u32 [1], at a multiple of 4. zero before and after
    pub laid: Spot,
    /// written: half [6][5120], at a multiple of 16
    pub output: Spot,
    /// 0..=6
    pub late: i32,
    /// read: f32 [6][80][32], at a multiple of 16; may be missing
    pub sums: Option<Spot>,
    /// read: u8 [1976832], at a multiple of 256; may be missing
    pub half: Option<Spot>,
    /// written: f32 [late][4], at a multiple of 16; may be missing
    pub pre: Option<Spot>,
    /// written: f32 [late][20], at a multiple of 16; may be missing
    pub mix: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawLatentAttend {
    status: u64,
    query: u64,
    raw: u64,
    norm: u64,
    ring: u64,
    positions: u64,
    valid: u64,
    sink: u64,
    angles: u64,
    groups: i32,
    ratio: i32,
    chosen: u64,
    cache: u64,
    scores: u64,
    taken: u64,
    made: u64,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    codes2: u64,
    high2: u64,
    scale2: u64,
    seen: u64,
    mid: u64,
    laid: u64,
    output: u64,
    late: i32,
    sums: u64,
    half: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawLatentAttend>() == 264 && std::mem::offset_of!(RawLatentAttend, mix) == 256);

impl LatentAttend {
    pub const NAME: &'static str = "attention_latent_attend";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(16), whole(512)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(512)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(16), whole(640)])
    }

    /// So many bytes `taken` has; none if the numbers make no size.
    pub fn taken_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(2), whole(4)])
    }

    /// So many bytes `made` has; none if the numbers make no size.
    pub fn made_bytes() -> Option<u64> {
        bytes(16, &[whole(7), whole(512)])
    }

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(1024), whole(2048)])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes() -> Option<u64> {
        bytes(32, &[whole(1024), whole(128)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(128), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(1024), whole(2048)])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes() -> Option<u64> {
        bytes(32, &[whole(1024), whole(128)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(128), whole(2)])
    }

    /// So many bytes `codes2` has; none if the numbers make no size.
    pub fn codes2_bytes() -> Option<u64> {
        bytes(8, &[whole(5120), whole(1024)])
    }

    /// So many bytes `high2` has; none if the numbers make no size.
    pub fn high2_bytes() -> Option<u64> {
        bytes(32, &[whole(5120), whole(64)])
    }

    /// So many bytes `scale2` has; none if the numbers make no size.
    pub fn scale2_bytes() -> Option<u64> {
        bytes(16, &[whole(5120), whole(64), whole(2)])
    }

    /// So many bytes `seen` has; none if the numbers make no size.
    pub fn seen_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8192)])
    }

    /// So many bytes `mid` has; none if the numbers make no size.
    pub fn mid_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(2048)])
    }

    /// So many bytes `laid` has; none if the numbers make no size.
    pub fn laid_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(5120)])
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
    pub fn pre_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(late: i32) -> Option<u64> {
        bytes(32, &[whole(late), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.ring.takes("ring", Self::ring_bytes(), 16)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.angles.takes("angles", Self::angles_bytes(), 16)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.chosen.takes("chosen", Self::chosen_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 4)?;
        self.scores.takes("scores", Self::scores_bytes(), 16)?;
        self.taken.takes("taken", Self::taken_bytes(), 4)?;
        self.made.takes("made", Self::made_bytes(), 16)?;
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.high0.takes("high0", Self::high0_bytes(), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.high1.takes("high1", Self::high1_bytes(), 16)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.codes2.takes("codes2", Self::codes2_bytes(), 16)?;
        self.high2.takes("high2", Self::high2_bytes(), 16)?;
        self.scale2.takes("scale2", Self::scale2_bytes(), 16)?;
        self.seen.takes("seen", Self::seen_bytes(), 16)?;
        self.mid.takes("mid", Self::mid_bytes(), 16)?;
        self.laid.takes("laid", Self::laid_bytes(), 4)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        range("late", &[self.late], 0..=6)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(), 16))?;
        self.half.map_or(Ok(()), |spot| spot.takes("half", Self::half_bytes(), 256))?;
        self.pre.map_or(Ok(()), |spot| spot.takes("pre", Self::pre_bytes(self.late), 16))?;
        self.mix.map_or(Ok(()), |spot| spot.takes("mix", Self::mix_bytes(self.late), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "query", self.query.first(Self::query_bytes()))),
            Some((Use::In, "raw", self.raw.first(Self::raw_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::InOut, "ring", self.ring.first(Self::ring_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::In, "sink", self.sink.first(Self::sink_bytes()))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes()))),
            Some((Use::In, "chosen", self.chosen.first(Self::chosen_bytes()))),
            Some((Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups)))),
            Some((Use::InOut, "scores", self.scores.first(Self::scores_bytes()))),
            Some((Use::InOut, "taken", self.taken.first(Self::taken_bytes()))),
            Some((Use::InOut, "made", self.made.first(Self::made_bytes()))),
            Some((Use::In, "codes0", self.codes0.first(Self::codes0_bytes()))),
            Some((Use::In, "high0", self.high0.first(Self::high0_bytes()))),
            Some((Use::In, "scale0", self.scale0.first(Self::scale0_bytes()))),
            Some((Use::In, "codes1", self.codes1.first(Self::codes1_bytes()))),
            Some((Use::In, "high1", self.high1.first(Self::high1_bytes()))),
            Some((Use::In, "scale1", self.scale1.first(Self::scale1_bytes()))),
            Some((Use::In, "codes2", self.codes2.first(Self::codes2_bytes()))),
            Some((Use::In, "high2", self.high2.first(Self::high2_bytes()))),
            Some((Use::In, "scale2", self.scale2.first(Self::scale2_bytes()))),
            Some((Use::InOut, "seen", self.seen.first(Self::seen_bytes()))),
            Some((Use::InOut, "mid", self.mid.first(Self::mid_bytes()))),
            Some((Use::InOut, "laid", self.laid.first(Self::laid_bytes()))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes()))),
            self.sums.map(|spot| (Use::In, "sums", spot.first(Self::sums_bytes()))),
            self.half.map(|spot| (Use::In, "half", spot.first(Self::half_bytes()))),
            self.pre.map(|spot| (Use::Out, "pre", spot.first(Self::pre_bytes(self.late)))),
            self.mix.map(|spot| (Use::Out, "mix", spot.first(Self::mix_bytes(self.late)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentAttend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentAttend {
            status: ground.address(self.status)?,
            query: ground.address(self.query)?,
            raw: ground.address(self.raw)?,
            norm: ground.address(self.norm)?,
            ring: ground.address(self.ring)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            sink: ground.address(self.sink)?,
            angles: ground.address(self.angles)?,
            groups: self.groups,
            ratio: self.ratio,
            chosen: ground.address(self.chosen)?,
            cache: ground.address(self.cache)?,
            scores: ground.address(self.scores)?,
            taken: ground.address(self.taken)?,
            made: ground.address(self.made)?,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            high1: ground.address(self.high1)?,
            scale1: ground.address(self.scale1)?,
            codes2: ground.address(self.codes2)?,
            high2: ground.address(self.high2)?,
            scale2: ground.address(self.scale2)?,
            seen: ground.address(self.seen)?,
            mid: ground.address(self.mid)?,
            laid: ground.address(self.laid)?,
            output: ground.address(self.output)?,
            late: self.late,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            half: self.half.map_or(Ok(0), |spot| ground.address(spot))?,
            pre: self.pre.map_or(Ok(0), |spot| ground.address(spot))?,
            mix: self.mix.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_attend)(&raw, queue) }, of.why)
    }
}

/// Six-row native projection before latent_near or latent_read
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentRaw {
    /// 1..=6
    pub rows: i32,
    /// 1..=30000000
    pub span: i32,
    /// read: u8 [span], at a multiple of 16
    pub matrix: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// written: half [rows][1280], at a multiple of 16
    pub low: Spot,
    /// written: half [6][8192], at a multiple of 16
    pub query: Spot,
    /// written: half [6][512], at a multiple of 16
    pub raw: Spot,
    /// written: f32 [512], at a multiple of 4
    pub norm: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentRaw {
    rows: i32,
    span: i32,
    matrix: u64,
    hidden: u64,
    low: u64,
    query: u64,
    raw: u64,
    norm: u64,
}
const _: () = assert!(size_of::<RawLatentRaw>() == 56 && std::mem::offset_of!(RawLatentRaw, norm) == 48);

impl LatentRaw {
    pub const NAME: &'static str = "attention_latent_raw";

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8192)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(512)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("span", &[self.span], 1..=30000000)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.low.takes("low", Self::low_bytes(self.rows), 16)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span))),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::Out, "low", self.low.first(Self::low_bytes(self.rows))),
            (Use::Out, "query", self.query.first(Self::query_bytes())),
            (Use::Out, "raw", self.raw.first(Self::raw_bytes())),
            (Use::Out, "norm", self.norm.first(Self::norm_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentRaw> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentRaw {
            rows: self.rows,
            span: self.span,
            matrix: ground.address(self.matrix)?,
            hidden: ground.address(self.hidden)?,
            low: ground.address(self.low)?,
            query: ground.address(self.query)?,
            raw: ground.address(self.raw)?,
            norm: ground.address(self.norm)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_raw)(&raw, queue) }, of.why)
    }
}

/// Absolute row positions and turns, slower ones when indexed
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentClock {
    /// 1..=6
    pub rows: i32,
    /// 0..=4091
    pub first: i32,
    pub indexed: bool,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// written: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// written: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// written: f32 [6][64], at a multiple of 4
    pub angles: Spot,
    /// written: u32 [6][16][640], at a multiple of 4; may be missing
    pub scores: Option<Spot>,
    /// written: u32 [6][2][4], at a multiple of 4; may be missing
    pub taken: Option<Spot>,
    /// written: half [7][512], at a multiple of 16; may be missing
    pub made: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawLatentClock {
    rows: i32,
    first: i32,
    indexed: i32,
    meta: u64,
    positions: u64,
    valid: u64,
    angles: u64,
    scores: u64,
    taken: u64,
    made: u64,
}
const _: () = assert!(size_of::<RawLatentClock>() == 72 && std::mem::offset_of!(RawLatentClock, made) == 64);

impl LatentClock {
    pub const NAME: &'static str = "attention_latent_clock";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(16), whole(640)])
    }

    /// So many bytes `taken` has; none if the numbers make no size.
    pub fn taken_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(2), whole(4)])
    }

    /// So many bytes `made` has; none if the numbers make no size.
    pub fn made_bytes() -> Option<u64> {
        bytes(16, &[whole(7), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("first", &[self.first], 0..=4091)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(), 4)?;
        self.scores.map_or(Ok(()), |spot| spot.takes("scores", Self::scores_bytes(), 4))?;
        self.taken.map_or(Ok(()), |spot| spot.takes("taken", Self::taken_bytes(), 4))?;
        self.made.map_or(Ok(()), |spot| spot.takes("made", Self::made_bytes(), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::Out, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::Out, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::Out, "angles", self.angles.first(Self::angles_bytes()))),
            self.scores.map(|spot| (Use::Out, "scores", spot.first(Self::scores_bytes()))),
            self.taken.map(|spot| (Use::Out, "taken", spot.first(Self::taken_bytes()))),
            self.made.map(|spot| (Use::Out, "made", spot.first(Self::made_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentClock> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentClock {
            rows: self.rows,
            first: self.first,
            indexed: i32::from(self.indexed),
            meta: ground.address(self.meta)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            scores: self.scores.map_or(Ok(0), |spot| ground.address(spot))?,
            taken: self.taken.map_or(Ok(0), |spot| ground.address(spot))?,
            made: self.made.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_clock)(&raw, queue) }, of.why)
    }
}

/// Absolute row positions and turns for up to four chats in one launch (indexed, and optionally non-indexed)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightClock {
    /// 0..=6
    pub counts: [i32; 4],
    pub both: bool,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta1: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// written: u64 [6], at a multiple of 8
    pub positions0: Spot,
    /// written: u64 [6], at a multiple of 8; may be missing
    pub positions1: Option<Spot>,
    /// written: u64 [6], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// written: u64 [6], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// written: u8 [6], at a multiple of 16
    pub valid0: Spot,
    /// written: u8 [6], at a multiple of 16; may be missing
    pub valid1: Option<Spot>,
    /// written: u8 [6], at a multiple of 16; may be missing
    pub valid2: Option<Spot>,
    /// written: u8 [6], at a multiple of 16; may be missing
    pub valid3: Option<Spot>,
    /// written: f32 [6][64], at a multiple of 16
    pub angles0: Spot,
    /// written: f32 [6][64], at a multiple of 16; may be missing
    pub angles1: Option<Spot>,
    /// written: f32 [6][64], at a multiple of 16; may be missing
    pub angles2: Option<Spot>,
    /// written: f32 [6][64], at a multiple of 16; may be missing
    pub angles3: Option<Spot>,
    /// written: u64 [6], at a multiple of 8; may be missing
    pub near_positions0: Option<Spot>,
    /// written: u64 [6], at a multiple of 8; may be missing
    pub near_positions1: Option<Spot>,
    /// written: u64 [6], at a multiple of 8; may be missing
    pub near_positions2: Option<Spot>,
    /// written: u64 [6], at a multiple of 8; may be missing
    pub near_positions3: Option<Spot>,
    /// written: u8 [6], at a multiple of 16; may be missing
    pub near_valid0: Option<Spot>,
    /// written: u8 [6], at a multiple of 16; may be missing
    pub near_valid1: Option<Spot>,
    /// written: u8 [6], at a multiple of 16; may be missing
    pub near_valid2: Option<Spot>,
    /// written: u8 [6], at a multiple of 16; may be missing
    pub near_valid3: Option<Spot>,
    /// written: f32 [6][64], at a multiple of 16; may be missing
    pub near_angles0: Option<Spot>,
    /// written: f32 [6][64], at a multiple of 16; may be missing
    pub near_angles1: Option<Spot>,
    /// written: f32 [6][64], at a multiple of 16; may be missing
    pub near_angles2: Option<Spot>,
    /// written: f32 [6][64], at a multiple of 16; may be missing
    pub near_angles3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawEightClock {
    counts: [i32; 4],
    both: i32,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    valid0: u64,
    valid1: u64,
    valid2: u64,
    valid3: u64,
    angles0: u64,
    angles1: u64,
    angles2: u64,
    angles3: u64,
    near_positions0: u64,
    near_positions1: u64,
    near_positions2: u64,
    near_positions3: u64,
    near_valid0: u64,
    near_valid1: u64,
    near_valid2: u64,
    near_valid3: u64,
    near_angles0: u64,
    near_angles1: u64,
    near_angles2: u64,
    near_angles3: u64,
}
const _: () = assert!(size_of::<RawEightClock>() == 248 && std::mem::offset_of!(RawEightClock, near_angles3) == 240);

impl EightClock {
    pub const NAME: &'static str = "attention_eight_clock";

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

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `positions2` has; none if the numbers make no size.
    pub fn positions2_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `positions3` has; none if the numbers make no size.
    pub fn positions3_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid0` has; none if the numbers make no size.
    pub fn valid0_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `valid1` has; none if the numbers make no size.
    pub fn valid1_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `valid2` has; none if the numbers make no size.
    pub fn valid2_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `valid3` has; none if the numbers make no size.
    pub fn valid3_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `angles0` has; none if the numbers make no size.
    pub fn angles0_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `angles1` has; none if the numbers make no size.
    pub fn angles1_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `angles2` has; none if the numbers make no size.
    pub fn angles2_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `angles3` has; none if the numbers make no size.
    pub fn angles3_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `near_positions0` has; none if the numbers make no size.
    pub fn near_positions0_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `near_positions1` has; none if the numbers make no size.
    pub fn near_positions1_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `near_positions2` has; none if the numbers make no size.
    pub fn near_positions2_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `near_positions3` has; none if the numbers make no size.
    pub fn near_positions3_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `near_valid0` has; none if the numbers make no size.
    pub fn near_valid0_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `near_valid1` has; none if the numbers make no size.
    pub fn near_valid1_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `near_valid2` has; none if the numbers make no size.
    pub fn near_valid2_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `near_valid3` has; none if the numbers make no size.
    pub fn near_valid3_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `near_angles0` has; none if the numbers make no size.
    pub fn near_angles0_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `near_angles1` has; none if the numbers make no size.
    pub fn near_angles1_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `near_angles2` has; none if the numbers make no size.
    pub fn near_angles2_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `near_angles3` has; none if the numbers make no size.
    pub fn near_angles3_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("counts", &self.counts, 0..=6)?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.map_or(Ok(()), |spot| spot.takes("meta1", Self::meta1_bytes(), 4))?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.positions0.takes("positions0", Self::positions0_bytes(), 8)?;
        self.positions1.map_or(Ok(()), |spot| spot.takes("positions1", Self::positions1_bytes(), 8))?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(), 8))?;
        self.valid0.takes("valid0", Self::valid0_bytes(), 16)?;
        self.valid1.map_or(Ok(()), |spot| spot.takes("valid1", Self::valid1_bytes(), 16))?;
        self.valid2.map_or(Ok(()), |spot| spot.takes("valid2", Self::valid2_bytes(), 16))?;
        self.valid3.map_or(Ok(()), |spot| spot.takes("valid3", Self::valid3_bytes(), 16))?;
        self.angles0.takes("angles0", Self::angles0_bytes(), 16)?;
        self.angles1.map_or(Ok(()), |spot| spot.takes("angles1", Self::angles1_bytes(), 16))?;
        self.angles2.map_or(Ok(()), |spot| spot.takes("angles2", Self::angles2_bytes(), 16))?;
        self.angles3.map_or(Ok(()), |spot| spot.takes("angles3", Self::angles3_bytes(), 16))?;
        self.near_positions0.map_or(Ok(()), |spot| spot.takes("near_positions0", Self::near_positions0_bytes(), 8))?;
        self.near_positions1.map_or(Ok(()), |spot| spot.takes("near_positions1", Self::near_positions1_bytes(), 8))?;
        self.near_positions2.map_or(Ok(()), |spot| spot.takes("near_positions2", Self::near_positions2_bytes(), 8))?;
        self.near_positions3.map_or(Ok(()), |spot| spot.takes("near_positions3", Self::near_positions3_bytes(), 8))?;
        self.near_valid0.map_or(Ok(()), |spot| spot.takes("near_valid0", Self::near_valid0_bytes(), 16))?;
        self.near_valid1.map_or(Ok(()), |spot| spot.takes("near_valid1", Self::near_valid1_bytes(), 16))?;
        self.near_valid2.map_or(Ok(()), |spot| spot.takes("near_valid2", Self::near_valid2_bytes(), 16))?;
        self.near_valid3.map_or(Ok(()), |spot| spot.takes("near_valid3", Self::near_valid3_bytes(), 16))?;
        self.near_angles0.map_or(Ok(()), |spot| spot.takes("near_angles0", Self::near_angles0_bytes(), 16))?;
        self.near_angles1.map_or(Ok(()), |spot| spot.takes("near_angles1", Self::near_angles1_bytes(), 16))?;
        self.near_angles2.map_or(Ok(()), |spot| spot.takes("near_angles2", Self::near_angles2_bytes(), 16))?;
        self.near_angles3.map_or(Ok(()), |spot| spot.takes("near_angles3", Self::near_angles3_bytes(), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            self.meta1.map(|spot| (Use::In, "meta1", spot.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::Out, "positions0", self.positions0.first(Self::positions0_bytes()))),
            self.positions1.map(|spot| (Use::Out, "positions1", spot.first(Self::positions1_bytes()))),
            self.positions2.map(|spot| (Use::Out, "positions2", spot.first(Self::positions2_bytes()))),
            self.positions3.map(|spot| (Use::Out, "positions3", spot.first(Self::positions3_bytes()))),
            Some((Use::Out, "valid0", self.valid0.first(Self::valid0_bytes()))),
            self.valid1.map(|spot| (Use::Out, "valid1", spot.first(Self::valid1_bytes()))),
            self.valid2.map(|spot| (Use::Out, "valid2", spot.first(Self::valid2_bytes()))),
            self.valid3.map(|spot| (Use::Out, "valid3", spot.first(Self::valid3_bytes()))),
            Some((Use::Out, "angles0", self.angles0.first(Self::angles0_bytes()))),
            self.angles1.map(|spot| (Use::Out, "angles1", spot.first(Self::angles1_bytes()))),
            self.angles2.map(|spot| (Use::Out, "angles2", spot.first(Self::angles2_bytes()))),
            self.angles3.map(|spot| (Use::Out, "angles3", spot.first(Self::angles3_bytes()))),
            self.near_positions0.map(|spot| (Use::Out, "near_positions0", spot.first(Self::near_positions0_bytes()))),
            self.near_positions1.map(|spot| (Use::Out, "near_positions1", spot.first(Self::near_positions1_bytes()))),
            self.near_positions2.map(|spot| (Use::Out, "near_positions2", spot.first(Self::near_positions2_bytes()))),
            self.near_positions3.map(|spot| (Use::Out, "near_positions3", spot.first(Self::near_positions3_bytes()))),
            self.near_valid0.map(|spot| (Use::Out, "near_valid0", spot.first(Self::near_valid0_bytes()))),
            self.near_valid1.map(|spot| (Use::Out, "near_valid1", spot.first(Self::near_valid1_bytes()))),
            self.near_valid2.map(|spot| (Use::Out, "near_valid2", spot.first(Self::near_valid2_bytes()))),
            self.near_valid3.map(|spot| (Use::Out, "near_valid3", spot.first(Self::near_valid3_bytes()))),
            self.near_angles0.map(|spot| (Use::Out, "near_angles0", spot.first(Self::near_angles0_bytes()))),
            self.near_angles1.map(|spot| (Use::Out, "near_angles1", spot.first(Self::near_angles1_bytes()))),
            self.near_angles2.map(|spot| (Use::Out, "near_angles2", spot.first(Self::near_angles2_bytes()))),
            self.near_angles3.map(|spot| (Use::Out, "near_angles3", spot.first(Self::near_angles3_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightClock> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightClock {
            counts: self.counts,
            both: i32::from(self.both),
            meta0: ground.address(self.meta0)?,
            meta1: self.meta1.map_or(Ok(0), |spot| ground.address(spot))?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            positions0: ground.address(self.positions0)?,
            positions1: self.positions1.map_or(Ok(0), |spot| ground.address(spot))?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            valid0: ground.address(self.valid0)?,
            valid1: self.valid1.map_or(Ok(0), |spot| ground.address(spot))?,
            valid2: self.valid2.map_or(Ok(0), |spot| ground.address(spot))?,
            valid3: self.valid3.map_or(Ok(0), |spot| ground.address(spot))?,
            angles0: ground.address(self.angles0)?,
            angles1: self.angles1.map_or(Ok(0), |spot| ground.address(spot))?,
            angles2: self.angles2.map_or(Ok(0), |spot| ground.address(spot))?,
            angles3: self.angles3.map_or(Ok(0), |spot| ground.address(spot))?,
            near_positions0: self.near_positions0.map_or(Ok(0), |spot| ground.address(spot))?,
            near_positions1: self.near_positions1.map_or(Ok(0), |spot| ground.address(spot))?,
            near_positions2: self.near_positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            near_positions3: self.near_positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            near_valid0: self.near_valid0.map_or(Ok(0), |spot| ground.address(spot))?,
            near_valid1: self.near_valid1.map_or(Ok(0), |spot| ground.address(spot))?,
            near_valid2: self.near_valid2.map_or(Ok(0), |spot| ground.address(spot))?,
            near_valid3: self.near_valid3.map_or(Ok(0), |spot| ground.address(spot))?,
            near_angles0: self.near_angles0.map_or(Ok(0), |spot| ground.address(spot))?,
            near_angles1: self.near_angles1.map_or(Ok(0), |spot| ground.address(spot))?,
            near_angles2: self.near_angles2.map_or(Ok(0), |spot| ground.address(spot))?,
            near_angles3: self.near_angles3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_clock)(&raw, queue) }, of.why)
    }
}

/// Native grouped and back projections of the six-row read
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentFinish {
    /// 1..=6
    pub rows: i32,
    /// 1..=30000000
    pub span: i32,
    /// read: u8 [span], at a multiple of 16
    pub matrix: Spot,
    /// read: half [6][8192], at a multiple of 16
    pub seen: Spot,
    /// work space: f32 [rows][10240], at a multiple of 4
    pub temp: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub partial: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentFinish {
    rows: i32,
    span: i32,
    matrix: u64,
    seen: u64,
    temp: u64,
    partial: u64,
}
const _: () = assert!(size_of::<RawLatentFinish>() == 40 && std::mem::offset_of!(RawLatentFinish, partial) == 32);

impl LatentFinish {
    pub const NAME: &'static str = "attention_latent_finish";

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `seen` has; none if the numbers make no size.
    pub fn seen_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8192)])
    }

    /// So many bytes `temp` has; none if the numbers make no size.
    pub fn temp_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10240)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("span", &[self.span], 1..=30000000)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.seen.takes("seen", Self::seen_bytes(), 16)?;
        self.temp.takes("temp", Self::temp_bytes(self.rows), 4)?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span))),
            (Use::In, "seen", self.seen.first(Self::seen_bytes())),
            (Use::Work, "temp", self.temp.first(Self::temp_bytes(self.rows))),
            (Use::Out, "partial", self.partial.first(Self::partial_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentFinish> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentFinish {
            rows: self.rows,
            span: self.span,
            matrix: ground.address(self.matrix)?,
            seen: ground.address(self.seen)?,
            temp: ground.address(self.temp)?,
            partial: ground.address(self.partial)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_finish)(&raw, queue) }, of.why)
    }
}

/// All Q8 split tiles on one rank, using a local box
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentSolo {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=6
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [1280][5120], at a multiple of 16
    pub qa: Spot,
    /// read: half [1280][160][2], at a multiple of 16
    pub qa_scale: Spot,
    /// read: u8 [512][5120], at a multiple of 16
    pub kv: Spot,
    /// read: half [512][160][2], at a multiple of 16
    pub kv_scale: Spot,
    /// read: f32 [1280], at a multiple of 4
    pub norm: Spot,
    /// work space: u16 [6][1792], at a multiple of 16
    pub work: Spot,
    /// written: half [6][1280], at a multiple of 16
    pub low: Spot,
    /// written: half [6][512], at a multiple of 16
    pub raw: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentSolo {
    status: u64,
    rows: i32,
    hidden: u64,
    qa: u64,
    qa_scale: u64,
    kv: u64,
    kv_scale: u64,
    norm: u64,
    work: u64,
    low: u64,
    raw: u64,
}
const _: () = assert!(size_of::<RawLatentSolo>() == 88 && std::mem::offset_of!(RawLatentSolo, raw) == 80);

impl LatentSolo {
    pub const NAME: &'static str = "attention_latent_solo";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `qa` has; none if the numbers make no size.
    pub fn qa_bytes() -> Option<u64> {
        bytes(8, &[whole(1280), whole(5120)])
    }

    /// So many bytes `qa_scale` has; none if the numbers make no size.
    pub fn qa_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(1280), whole(160), whole(2)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(5120)])
    }

    /// So many bytes `kv_scale` has; none if the numbers make no size.
    pub fn kv_scale_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(160), whole(2)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(1280)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1792)])
    }

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(1280)])
    }

    /// So many bytes `raw` has; none if the numbers make no size.
    pub fn raw_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=6)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.qa.takes("qa", Self::qa_bytes(), 16)?;
        self.qa_scale.takes("qa_scale", Self::qa_scale_bytes(), 16)?;
        self.kv.takes("kv", Self::kv_bytes(), 16)?;
        self.kv_scale.takes("kv_scale", Self::kv_scale_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.low.takes("low", Self::low_bytes(), 16)?;
        self.raw.takes("raw", Self::raw_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "qa", self.qa.first(Self::qa_bytes())),
            (Use::In, "qa_scale", self.qa_scale.first(Self::qa_scale_bytes())),
            (Use::In, "kv", self.kv.first(Self::kv_bytes())),
            (Use::In, "kv_scale", self.kv_scale.first(Self::kv_scale_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::Work, "work", self.work.first(Self::work_bytes())),
            (Use::Out, "low", self.low.first(Self::low_bytes())),
            (Use::Out, "raw", self.raw.first(Self::raw_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentSolo> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentSolo {
            status: ground.address(self.status)?,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            qa: ground.address(self.qa)?,
            qa_scale: ground.address(self.qa_scale)?,
            kv: ground.address(self.kv)?,
            kv_scale: ground.address(self.kv_scale)?,
            norm: ground.address(self.norm)?,
            work: ground.address(self.work)?,
            low: ground.address(self.low)?,
            raw: ground.address(self.raw)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_solo)(&raw, queue) }, of.why)
    }
}

/// Set group angles, snapshot a partial pair and reset tile counters
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentReset {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=4092
    pub rows: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// written: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
    /// written: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// written: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// written: f32 [rows + 1][64], at a multiple of 4
    pub angles: Spot,
    /// written: f32 [2][512], at a multiple of 4; may be missing
    pub partial: Option<Spot>,
    /// read: f32 [256][2][512], at a multiple of 4; may be missing
    pub tails: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawLatentReset {
    status: u64,
    rows: i32,
    meta: u64,
    state: u64,
    positions: u64,
    valid: u64,
    angles: u64,
    partial: u64,
    tails: u64,
}
const _: () = assert!(size_of::<RawLatentReset>() == 72 && std::mem::offset_of!(RawLatentReset, tails) == 64);

impl LatentReset {
    pub const NAME: &'static str = "attention_latent_reset";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(1)), whole(64)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes() -> Option<u64> {
        bytes(32, &[whole(2), whole(512)])
    }

    /// So many bytes `tails` has; none if the numbers make no size.
    pub fn tails_bytes() -> Option<u64> {
        bytes(32, &[whole(256), whole(2), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=4092)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.partial.map_or(Ok(()), |spot| spot.takes("partial", Self::partial_bytes(), 4))?;
        self.tails.map_or(Ok(()), |spot| spot.takes("tails", Self::tails_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "meta", self.meta.first(Self::meta_bytes()))),
            Some((Use::Out, "state", self.state.first(Self::state_bytes(self.rows)))),
            Some((Use::Out, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::Out, "valid", self.valid.first(Self::valid_bytes(self.rows)))),
            Some((Use::Out, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            self.partial.map(|spot| (Use::Out, "partial", spot.first(Self::partial_bytes()))),
            self.tails.map(|spot| (Use::In, "tails", spot.first(Self::tails_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentReset> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentReset {
            status: ground.address(self.status)?,
            rows: self.rows,
            meta: ground.address(self.meta)?,
            state: ground.address(self.state)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            partial: self.partial.map_or(Ok(0), |spot| ground.address(spot))?,
            tails: self.tails.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_reset)(&raw, queue) }, of.why)
    }
}

/// Append complete groups of compressed keys at absolute positions
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentAppend {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 1..=4092
    pub rows: i32,
    /// 1..=2
    pub ratio: i32,
    /// 1..=1048576
    pub groups: i32,
    /// read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [rows + 1][64], at a multiple of 4
    pub angles: Spot,
    /// read: f32 [512], at a multiple of 4
    pub norm: Spot,
    /// read: f32 [128], at a multiple of 4
    pub key_norm: Spot,
    /// read: f32 [8][4][16][32][4], at a multiple of 4
    pub wk: Spot,
    /// read: f32 [2][512], at a multiple of 4; may be missing
    pub partial: Option<Spot>,
    /// read and written: f32 [256][2][512], at a multiple of 4; may be missing
    pub tails: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16
    pub cache: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub compact: Spot,
    /// written: half [rows][128], at a multiple of 16
    pub turned: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentAppend {
    status: u64,
    rows: i32,
    ratio: i32,
    groups: i32,
    state: u64,
    positions: u64,
    valid: u64,
    angles: u64,
    norm: u64,
    key_norm: u64,
    wk: u64,
    partial: u64,
    tails: u64,
    cache: u64,
    compact: u64,
    turned: u64,
}
const _: () = assert!(size_of::<RawLatentAppend>() == 120 && std::mem::offset_of!(RawLatentAppend, turned) == 112);

impl LatentAppend {
    pub const NAME: &'static str = "attention_latent_append";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(1)), whole(64)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `key_norm` has; none if the numbers make no size.
    pub fn key_norm_bytes() -> Option<u64> {
        bytes(32, &[whole(128)])
    }

    /// So many bytes `wk` has; none if the numbers make no size.
    pub fn wk_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(4), whole(16), whole(32), whole(4)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes() -> Option<u64> {
        bytes(32, &[whole(2), whole(512)])
    }

    /// So many bytes `tails` has; none if the numbers make no size.
    pub fn tails_bytes() -> Option<u64> {
        bytes(32, &[whole(256), whole(2), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `compact` has; none if the numbers make no size.
    pub fn compact_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `turned` has; none if the numbers make no size.
    pub fn turned_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=4092)?;
        range("ratio", &[self.ratio], 1..=2)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 4)?;
        self.key_norm.takes("key_norm", Self::key_norm_bytes(), 4)?;
        self.wk.takes("wk", Self::wk_bytes(), 4)?;
        self.partial.map_or(Ok(()), |spot| spot.takes("partial", Self::partial_bytes(), 4))?;
        self.tails.map_or(Ok(()), |spot| spot.takes("tails", Self::tails_bytes(), 4))?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.compact.takes("compact", Self::compact_bytes(self.rows), 16)?;
        self.turned.takes("turned", Self::turned_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::InOut, "state", self.state.first(Self::state_bytes(self.rows)))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "key_norm", self.key_norm.first(Self::key_norm_bytes()))),
            Some((Use::In, "wk", self.wk.first(Self::wk_bytes()))),
            self.partial.map(|spot| (Use::In, "partial", spot.first(Self::partial_bytes()))),
            self.tails.map(|spot| (Use::InOut, "tails", spot.first(Self::tails_bytes()))),
            Some((Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.groups)))),
            Some((Use::Out, "compact", self.compact.first(Self::compact_bytes(self.rows)))),
            Some((Use::Out, "turned", self.turned.first(Self::turned_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentAppend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentAppend {
            status: ground.address(self.status)?,
            rows: self.rows,
            ratio: self.ratio,
            groups: self.groups,
            state: ground.address(self.state)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            norm: ground.address(self.norm)?,
            key_norm: ground.address(self.key_norm)?,
            wk: ground.address(self.wk)?,
            partial: self.partial.map_or(Ok(0), |spot| ground.address(spot))?,
            tails: self.tails.map_or(Ok(0), |spot| ground.address(spot))?,
            cache: ground.address(self.cache)?,
            compact: ground.address(self.compact)?,
            turned: ground.address(self.turned)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_append)(&raw, queue) }, of.why)
    }
}

/// Score eight heads and post striped partials, six rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentSeekMixed {
    /// 0..=3
    pub rank: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read: half [6][8][128], at a multiple of 16
    pub query: Spot,
    /// read: half [6][8], at a multiple of 16
    pub weights: Spot,
    /// 1..=1048576
    pub capacity: i32,
    /// read: u8 [capacity][356], at a multiple of 16
    pub cache: Spot,
    /// read: i32 [6][2048], at a multiple of 4; may be missing
    pub blocks: Option<Spot>,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub box2: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub box3: Spot,
    /// read and written: u64 [4], at a multiple of 8
    pub stats: Spot,
    /// written: i32 [12294], at a multiple of 4
    pub counts: Spot,
    /// read and written: u32 [1], at a multiple of 4. set first fault on an invalid shortlist index
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentSeekMixed {
    rank: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    query: u64,
    weights: u64,
    capacity: i32,
    cache: u64,
    blocks: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    stats: u64,
    counts: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawLatentSeekMixed>() == 128 && std::mem::offset_of!(RawLatentSeekMixed, status) == 120);

impl LatentSeekMixed {
    pub const NAME: &'static str = "attention_latent_seek_mixed";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(capacity: i32) -> Option<u64> {
        bytes(8, &[whole(capacity), whole(356)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(2048)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `stats` has; none if the numbers make no size.
    pub fn stats_bytes() -> Option<u64> {
        bytes(64, &[whole(4)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(12294)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(), 16)?;
        range("capacity", &[self.capacity], 1..=1048576)?;
        self.cache.takes("cache", Self::cache_bytes(self.capacity), 16)?;
        self.blocks.map_or(Ok(()), |spot| spot.takes("blocks", Self::blocks_bytes(), 4))?;
        self.box0.takes("box0", Self::box0_bytes(self.groups), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.groups), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.groups), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.groups), 16)?;
        self.stats.takes("stats", Self::stats_bytes(), 8)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::In, "query", self.query.first(Self::query_bytes()))),
            Some((Use::In, "weights", self.weights.first(Self::weights_bytes()))),
            Some((Use::In, "cache", self.cache.first(Self::cache_bytes(self.capacity)))),
            self.blocks.map(|spot| (Use::In, "blocks", spot.first(Self::blocks_bytes()))),
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.groups)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.groups)))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.groups)))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.groups)))),
            Some((Use::InOut, "stats", self.stats.first(Self::stats_bytes()))),
            Some((Use::Out, "counts", self.counts.first(Self::counts_bytes()))),
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentSeekMixed> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentSeekMixed {
            rank: self.rank,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
            capacity: self.capacity,
            cache: ground.address(self.cache)?,
            blocks: self.blocks.map_or(Ok(0), |spot| ground.address(spot))?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            stats: ground.address(self.stats)?,
            counts: ground.address(self.counts)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_seek_mixed)(&raw, queue) }, of.why)
    }
}

/// Angles of the index questions and visible positions in a full or restricted index
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentIndexClock {
    /// 1..=6
    pub rows: i32,
    pub narrow: bool,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// written: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// written: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// written: f32 [6][64], at a multiple of 4
    pub angles: Spot,
    /// written: u64 [4], at a multiple of 8
    pub stats: Spot,
    /// written: half [6][8][128], at a multiple of 16. clear padded rows before ASK
    pub query: Spot,
    /// written: half [6][8], at a multiple of 16
    pub weights: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentIndexClock {
    rows: i32,
    narrow: i32,
    meta: u64,
    positions: u64,
    valid: u64,
    angles: u64,
    stats: u64,
    query: u64,
    weights: u64,
}
const _: () = assert!(size_of::<RawLatentIndexClock>() == 64 && std::mem::offset_of!(RawLatentIndexClock, weights) == 56);

impl LatentIndexClock {
    pub const NAME: &'static str = "attention_latent_index_clock";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `stats` has; none if the numbers make no size.
    pub fn stats_bytes() -> Option<u64> {
        bytes(64, &[whole(4)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(8)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(), 4)?;
        self.stats.takes("stats", Self::stats_bytes(), 8)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::Out, "positions", self.positions.first(Self::positions_bytes())),
            (Use::Out, "valid", self.valid.first(Self::valid_bytes())),
            (Use::Out, "angles", self.angles.first(Self::angles_bytes())),
            (Use::Out, "stats", self.stats.first(Self::stats_bytes())),
            (Use::Out, "query", self.query.first(Self::query_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentIndexClock> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentIndexClock {
            rows: self.rows,
            narrow: i32::from(self.narrow),
            meta: ground.address(self.meta)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            stats: ground.address(self.stats)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_index_clock)(&raw, queue) }, of.why)
    }
}

/// Index clock, queries, and head weights for up to eight rows of up to four chats in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightIndexAsk {
    /// 1..=8
    pub rows: i32,
    /// 0..=6
    pub counts: [i32; 4],
    pub narrow: bool,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta1: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// read: half [rows][1280], at a multiple of 16
    pub low: Spot,
    /// read: half [1024][1280], at a multiple of 16
    pub matrix: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [8][5120], at a multiple of 16
    pub project: Spot,
    /// written: u64 [8], at a multiple of 8
    pub positions: Spot,
    /// written: u8 [8], at a multiple of 16
    pub valid: Spot,
    /// written: u64 [4], at a multiple of 8
    pub stats: Spot,
    /// written: half [8][8][128], at a multiple of 16
    pub query: Spot,
    /// written: half [8][8], at a multiple of 16
    pub weights: Spot,
}

#[repr(C)]
pub(crate) struct RawEightIndexAsk {
    rows: i32,
    counts: [i32; 4],
    narrow: i32,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    low: u64,
    matrix: u64,
    hidden: u64,
    project: u64,
    positions: u64,
    valid: u64,
    stats: u64,
    query: u64,
    weights: u64,
}
const _: () = assert!(size_of::<RawEightIndexAsk>() == 128 && std::mem::offset_of!(RawEightIndexAsk, weights) == 120);

impl EightIndexAsk {
    pub const NAME: &'static str = "attention_eight_index_ask";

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

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(1280)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `project` has; none if the numbers make no size.
    pub fn project_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(5120)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(8)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(8)])
    }

    /// So many bytes `stats` has; none if the numbers make no size.
    pub fn stats_bytes() -> Option<u64> {
        bytes(64, &[whole(4)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(8)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("counts", &self.counts, 0..=6)?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.map_or(Ok(()), |spot| spot.takes("meta1", Self::meta1_bytes(), 4))?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.low.takes("low", Self::low_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.project.takes("project", Self::project_bytes(), 16)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.stats.takes("stats", Self::stats_bytes(), 8)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            self.meta1.map(|spot| (Use::In, "meta1", spot.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::In, "low", self.low.first(Self::low_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "project", self.project.first(Self::project_bytes()))),
            Some((Use::Out, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::Out, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::Out, "stats", self.stats.first(Self::stats_bytes()))),
            Some((Use::Out, "query", self.query.first(Self::query_bytes()))),
            Some((Use::Out, "weights", self.weights.first(Self::weights_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightIndexAsk> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightIndexAsk {
            rows: self.rows,
            counts: self.counts,
            narrow: i32::from(self.narrow),
            meta0: ground.address(self.meta0)?,
            meta1: self.meta1.map_or(Ok(0), |spot| ground.address(spot))?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            low: ground.address(self.low)?,
            matrix: ground.address(self.matrix)?,
            hidden: ground.address(self.hidden)?,
            project: ground.address(self.project)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            stats: ground.address(self.stats)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_index_ask)(&raw, queue) }, of.why)
    }
}

/// Layer 20 OWN6 tells all four cards the largest of each four neighbouring sums, as the block search orders them
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentShare {
    /// read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [6], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [6], at a multiple of 16
    pub valid: Spot,
    /// read and written: u16 [6][up(groups, 512)], at a multiple of 16
    pub inbox: Spot,
    /// read and written: i32 [12294], at a multiple of 4
    pub counts: Spot,
    /// written: u16 [6][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
    /// read and written: u16 [6][up(groups, 512) / 4], at a multiple of 16
    pub table0: Spot,
    /// read and written: u16 [6][up(groups, 512) / 4], at a multiple of 16
    pub table1: Spot,
    /// read and written: u16 [6][up(groups, 512) / 4], at a multiple of 16
    pub table2: Spot,
    /// read and written: u16 [6][up(groups, 512) / 4], at a multiple of 16
    pub table3: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentShare {
    status: u64,
    rank: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    inbox: u64,
    counts: u64,
    sums: u64,
    table0: u64,
    table1: u64,
    table2: u64,
    table3: u64,
}
const _: () = assert!(size_of::<RawLatentShare>() == 96 && std::mem::offset_of!(RawLatentShare, table3) == 88);

impl LatentShare {
    pub const NAME: &'static str = "attention_latent_share";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `inbox` has; none if the numbers make no size.
    pub fn inbox_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), up(whole(groups), whole(512))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(12294)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table0` has; none if the numbers make no size.
    pub fn table0_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table1` has; none if the numbers make no size.
    pub fn table1_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table2` has; none if the numbers make no size.
    pub fn table2_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table3` has; none if the numbers make no size.
    pub fn table3_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(6), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.inbox.takes("inbox", Self::inbox_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        self.table0.takes("table0", Self::table0_bytes(self.groups), 16)?;
        self.table1.takes("table1", Self::table1_bytes(self.groups), 16)?;
        self.table2.takes("table2", Self::table2_bytes(self.groups), 16)?;
        self.table3.takes("table3", Self::table3_bytes(self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::InOut, "inbox", self.inbox.first(Self::inbox_bytes(self.groups))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
            (Use::Out, "sums", self.sums.first(Self::sums_bytes(self.groups))),
            (Use::InOut, "table0", self.table0.first(Self::table0_bytes(self.groups))),
            (Use::InOut, "table1", self.table1.first(Self::table1_bytes(self.groups))),
            (Use::InOut, "table2", self.table2.first(Self::table2_bytes(self.groups))),
            (Use::InOut, "table3", self.table3.first(Self::table3_bytes(self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentShare> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentShare {
            status: ground.address(self.status)?,
            rank: self.rank,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            inbox: ground.address(self.inbox)?,
            counts: ground.address(self.counts)?,
            sums: ground.address(self.sums)?,
            table0: ground.address(self.table0)?,
            table1: ground.address(self.table1)?,
            table2: ground.address(self.table2)?,
            table3: ground.address(self.table3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_share)(&raw, queue) }, of.why)
    }
}

/// Layer 20, latent_blocks for a round, from the tables of latent_share
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentShort {
    /// 1..=6
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: u16 [rows][up(groups, 512) / 4], at a multiple of 4
    pub fours: Spot,
    /// written: i32 [rows][2048], at a multiple of 4
    pub blocks: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentShort {
    rows: i32,
    groups: i32,
    positions: u64,
    valid: u64,
    fours: u64,
    blocks: u64,
}
const _: () = assert!(size_of::<RawLatentShort>() == 40 && std::mem::offset_of!(RawLatentShort, blocks) == 32);

impl LatentShort {
    pub const NAME: &'static str = "attention_latent_short";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `fours` has; none if the numbers make no size.
    pub fn fours_bytes(rows: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.fours.takes("fours", Self::fours_bytes(self.rows, self.groups), 4)?;
        self.blocks.takes("blocks", Self::blocks_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::In, "fours", self.fours.first(Self::fours_bytes(self.rows, self.groups))),
            (Use::Out, "blocks", self.blocks.first(Self::blocks_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentShort> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentShort {
            rows: self.rows,
            groups: self.groups,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            fours: ground.address(self.fours)?,
            blocks: ground.address(self.blocks)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_short)(&raw, queue) }, of.why)
    }
}

/// Score eight heads and post striped partials for up to four chats and eight rows, proportional to each chat's length
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightSeekMixed {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 1..=8
    pub rows: i32,
    /// 0..=6
    pub counts_chat: [i32; 4],
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [8], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [8], at a multiple of 16
    pub valid: Spot,
    /// read: half [8][8][128], at a multiple of 16
    pub query: Spot,
    /// read: half [8][8], at a multiple of 16
    pub weights: Spot,
    /// 1..=1048576
    pub capacity: i32,
    /// read: u8 [capacity][356], at a multiple of 16
    pub cache0: Spot,
    /// read: u8 [capacity][356], at a multiple of 16; may be missing
    pub cache1: Option<Spot>,
    /// read: u8 [capacity][356], at a multiple of 16; may be missing
    pub cache2: Option<Spot>,
    /// read: u8 [capacity][356], at a multiple of 16; may be missing
    pub cache3: Option<Spot>,
    /// read: i32 [rows][2048], at a multiple of 4; may be missing
    pub blocks: Option<Spot>,
    /// read and written: u16 [8][up(groups, 512)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u16 [8][up(groups, 512)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u16 [8][up(groups, 512)], at a multiple of 16
    pub box2: Spot,
    /// read and written: u16 [8][up(groups, 512)], at a multiple of 16
    pub box3: Spot,
    /// read and written: u64 [4], at a multiple of 8
    pub stats: Spot,
    /// written: i32 [16392], at a multiple of 4
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawEightSeekMixed {
    status: u64,
    rank: i32,
    rows: i32,
    counts_chat: [i32; 4],
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    query: u64,
    weights: u64,
    capacity: i32,
    cache0: u64,
    cache1: u64,
    cache2: u64,
    cache3: u64,
    blocks: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    stats: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawEightSeekMixed>() == 168 && std::mem::offset_of!(RawEightSeekMixed, counts) == 160);

impl EightSeekMixed {
    pub const NAME: &'static str = "attention_eight_seek_mixed";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(8)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(8)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(8)])
    }

    /// So many bytes `cache0` has; none if the numbers make no size.
    pub fn cache0_bytes(capacity: i32) -> Option<u64> {
        bytes(8, &[whole(capacity), whole(356)])
    }

    /// So many bytes `cache1` has; none if the numbers make no size.
    pub fn cache1_bytes(capacity: i32) -> Option<u64> {
        bytes(8, &[whole(capacity), whole(356)])
    }

    /// So many bytes `cache2` has; none if the numbers make no size.
    pub fn cache2_bytes(capacity: i32) -> Option<u64> {
        bytes(8, &[whole(capacity), whole(356)])
    }

    /// So many bytes `cache3` has; none if the numbers make no size.
    pub fn cache3_bytes(capacity: i32) -> Option<u64> {
        bytes(8, &[whole(capacity), whole(356)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), up(whole(groups), whole(512))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), up(whole(groups), whole(512))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), up(whole(groups), whole(512))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), up(whole(groups), whole(512))])
    }

    /// So many bytes `stats` has; none if the numbers make no size.
    pub fn stats_bytes() -> Option<u64> {
        bytes(64, &[whole(4)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(16392)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=8)?;
        range("counts_chat", &self.counts_chat, 0..=6)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.query.takes("query", Self::query_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(), 16)?;
        range("capacity", &[self.capacity], 1..=1048576)?;
        self.cache0.takes("cache0", Self::cache0_bytes(self.capacity), 16)?;
        self.cache1.map_or(Ok(()), |spot| spot.takes("cache1", Self::cache1_bytes(self.capacity), 16))?;
        self.cache2.map_or(Ok(()), |spot| spot.takes("cache2", Self::cache2_bytes(self.capacity), 16))?;
        self.cache3.map_or(Ok(()), |spot| spot.takes("cache3", Self::cache3_bytes(self.capacity), 16))?;
        self.blocks.map_or(Ok(()), |spot| spot.takes("blocks", Self::blocks_bytes(self.rows), 4))?;
        self.box0.takes("box0", Self::box0_bytes(self.groups), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.groups), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.groups), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.groups), 16)?;
        self.stats.takes("stats", Self::stats_bytes(), 8)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::In, "query", self.query.first(Self::query_bytes()))),
            Some((Use::In, "weights", self.weights.first(Self::weights_bytes()))),
            Some((Use::In, "cache0", self.cache0.first(Self::cache0_bytes(self.capacity)))),
            self.cache1.map(|spot| (Use::In, "cache1", spot.first(Self::cache1_bytes(self.capacity)))),
            self.cache2.map(|spot| (Use::In, "cache2", spot.first(Self::cache2_bytes(self.capacity)))),
            self.cache3.map(|spot| (Use::In, "cache3", spot.first(Self::cache3_bytes(self.capacity)))),
            self.blocks.map(|spot| (Use::In, "blocks", spot.first(Self::blocks_bytes(self.rows)))),
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.groups)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.groups)))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.groups)))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.groups)))),
            Some((Use::InOut, "stats", self.stats.first(Self::stats_bytes()))),
            Some((Use::Out, "counts", self.counts.first(Self::counts_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightSeekMixed> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightSeekMixed {
            status: ground.address(self.status)?,
            rank: self.rank,
            rows: self.rows,
            counts_chat: self.counts_chat,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
            capacity: self.capacity,
            cache0: ground.address(self.cache0)?,
            cache1: self.cache1.map_or(Ok(0), |spot| ground.address(spot))?,
            cache2: self.cache2.map_or(Ok(0), |spot| ground.address(spot))?,
            cache3: self.cache3.map_or(Ok(0), |spot| ground.address(spot))?,
            blocks: self.blocks.map_or(Ok(0), |spot| ground.address(spot))?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            stats: ground.address(self.stats)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_seek_mixed)(&raw, queue) }, of.why)
    }
}

/// Sum four cards' striped partials for this rank's quarter, up to eight rows of up to four chats
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightOwn {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 1..=8
    pub rows: i32,
    /// 0..=6
    pub counts_chat: [i32; 4],
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [8], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [8], at a multiple of 16
    pub valid: Spot,
    /// read and written: u16 [8][up(groups, 512)], at a multiple of 16
    pub inbox: Spot,
    /// read and written: i32 [16392], at a multiple of 4
    pub counts: Spot,
    /// written: u16 [8][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
}

#[repr(C)]
pub(crate) struct RawEightOwn {
    status: u64,
    rank: i32,
    rows: i32,
    counts_chat: [i32; 4],
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    inbox: u64,
    counts: u64,
    sums: u64,
}
const _: () = assert!(size_of::<RawEightOwn>() == 80 && std::mem::offset_of!(RawEightOwn, sums) == 72);

impl EightOwn {
    pub const NAME: &'static str = "attention_eight_own";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(8)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(8)])
    }

    /// So many bytes `inbox` has; none if the numbers make no size.
    pub fn inbox_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), up(whole(groups), whole(512))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(16392)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=8)?;
        range("counts_chat", &self.counts_chat, 0..=6)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.inbox.takes("inbox", Self::inbox_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::InOut, "inbox", self.inbox.first(Self::inbox_bytes(self.groups))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
            (Use::Out, "sums", self.sums.first(Self::sums_bytes(self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightOwn> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightOwn {
            status: ground.address(self.status)?,
            rank: self.rank,
            rows: self.rows,
            counts_chat: self.counts_chat,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            inbox: ground.address(self.inbox)?,
            counts: ground.address(self.counts)?,
            sums: ground.address(self.sums)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_own)(&raw, queue) }, of.why)
    }
}

/// Layer 20 eight_own plus four-neighbour score maxima to all four cards, up to eight rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightShare {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 1..=8
    pub rows: i32,
    /// 0..=6
    pub counts_chat: [i32; 4],
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [8], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [8], at a multiple of 16
    pub valid: Spot,
    /// read and written: u16 [8][up(groups, 512)], at a multiple of 16
    pub inbox: Spot,
    /// read and written: i32 [16392], at a multiple of 4
    pub counts: Spot,
    /// written: u16 [8][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
    /// read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16
    pub table0: Spot,
    /// read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16
    pub table1: Spot,
    /// read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16
    pub table2: Spot,
    /// read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16
    pub table3: Spot,
}

#[repr(C)]
pub(crate) struct RawEightShare {
    status: u64,
    rank: i32,
    rows: i32,
    counts_chat: [i32; 4],
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    inbox: u64,
    counts: u64,
    sums: u64,
    table0: u64,
    table1: u64,
    table2: u64,
    table3: u64,
}
const _: () = assert!(size_of::<RawEightShare>() == 112 && std::mem::offset_of!(RawEightShare, table3) == 104);

impl EightShare {
    pub const NAME: &'static str = "attention_eight_share";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(8)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(8)])
    }

    /// So many bytes `inbox` has; none if the numbers make no size.
    pub fn inbox_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), up(whole(groups), whole(512))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(16392)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table0` has; none if the numbers make no size.
    pub fn table0_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table1` has; none if the numbers make no size.
    pub fn table1_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table2` has; none if the numbers make no size.
    pub fn table2_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table3` has; none if the numbers make no size.
    pub fn table3_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=8)?;
        range("counts_chat", &self.counts_chat, 0..=6)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.inbox.takes("inbox", Self::inbox_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        self.table0.takes("table0", Self::table0_bytes(self.groups), 16)?;
        self.table1.takes("table1", Self::table1_bytes(self.groups), 16)?;
        self.table2.takes("table2", Self::table2_bytes(self.groups), 16)?;
        self.table3.takes("table3", Self::table3_bytes(self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::InOut, "inbox", self.inbox.first(Self::inbox_bytes(self.groups))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
            (Use::Out, "sums", self.sums.first(Self::sums_bytes(self.groups))),
            (Use::InOut, "table0", self.table0.first(Self::table0_bytes(self.groups))),
            (Use::InOut, "table1", self.table1.first(Self::table1_bytes(self.groups))),
            (Use::InOut, "table2", self.table2.first(Self::table2_bytes(self.groups))),
            (Use::InOut, "table3", self.table3.first(Self::table3_bytes(self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightShare> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightShare {
            status: ground.address(self.status)?,
            rank: self.rank,
            rows: self.rows,
            counts_chat: self.counts_chat,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            inbox: ground.address(self.inbox)?,
            counts: ground.address(self.counts)?,
            sums: ground.address(self.sums)?,
            table0: ground.address(self.table0)?,
            table1: ground.address(self.table1)?,
            table2: ground.address(self.table2)?,
            table3: ground.address(self.table3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_share)(&raw, queue) }, of.why)
    }
}

/// Post this rank's top-512 candidates into all four cards' 8-row mailboxes
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightSend {
    /// 0..=3
    pub rank: i32,
    /// 1..=8
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    pub told: bool,
    /// read: u64 [8], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [8], at a multiple of 16
    pub valid: Spot,
    /// read: u16 [8][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
    /// read and written: i32 [16392], at a multiple of 4
    pub counts: Spot,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail3: Spot,
}

#[repr(C)]
pub(crate) struct RawEightSend {
    rank: i32,
    rows: i32,
    groups: i32,
    ratio: i32,
    told: i32,
    positions: u64,
    valid: u64,
    sums: u64,
    counts: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
}
const _: () = assert!(size_of::<RawEightSend>() == 88 && std::mem::offset_of!(RawEightSend, mail3) == 80);

impl EightSend {
    pub const NAME: &'static str = "attention_eight_send";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(8)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(8)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(16392)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=8)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::In, "sums", self.sums.first(Self::sums_bytes(self.groups))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
            (Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes())),
            (Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes())),
            (Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes())),
            (Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightSend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightSend {
            rank: self.rank,
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            told: i32::from(self.told),
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            sums: ground.address(self.sums)?,
            counts: ground.address(self.counts)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_send)(&raw, queue) }, of.why)
    }
}

/// Fused eight_own/share + eight_send in one 80-block cooperative launch, up to eight rows of up to four chats
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightContend {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 0..=3
    pub rank: i32,
    /// 1..=8
    pub rows: i32,
    /// 0..=6
    pub counts_chat: [i32; 4],
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [8], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [8], at a multiple of 16
    pub valid: Spot,
    /// read and written: u16 [8][up(groups, 512)], at a multiple of 16
    pub inbox: Spot,
    /// read and written: i32 [16392], at a multiple of 4
    pub counts: Spot,
    /// work space: u16 [8][up(groups, 512) / 4], at a multiple of 16
    pub sums: Spot,
    /// read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16; may be missing
    pub table0: Option<Spot>,
    /// read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16; may be missing
    pub table1: Option<Spot>,
    /// read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16; may be missing
    pub table2: Option<Spot>,
    /// read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16; may be missing
    pub table3: Option<Spot>,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail0: Spot,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail3: Spot,
}

#[repr(C)]
pub(crate) struct RawEightContend {
    status: u64,
    rank: i32,
    rows: i32,
    counts_chat: [i32; 4],
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    inbox: u64,
    counts: u64,
    sums: u64,
    table0: u64,
    table1: u64,
    table2: u64,
    table3: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
}
const _: () = assert!(size_of::<RawEightContend>() == 144 && std::mem::offset_of!(RawEightContend, mail3) == 136);

impl EightContend {
    pub const NAME: &'static str = "attention_eight_contend";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(8)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(8)])
    }

    /// So many bytes `inbox` has; none if the numbers make no size.
    pub fn inbox_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), up(whole(groups), whole(512))])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(16392)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table0` has; none if the numbers make no size.
    pub fn table0_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table1` has; none if the numbers make no size.
    pub fn table1_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table2` has; none if the numbers make no size.
    pub fn table2_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `table3` has; none if the numbers make no size.
    pub fn table3_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=8)?;
        range("counts_chat", &self.counts_chat, 0..=6)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.inbox.takes("inbox", Self::inbox_bytes(self.groups), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 4)?;
        self.sums.takes("sums", Self::sums_bytes(self.groups), 16)?;
        self.table0.map_or(Ok(()), |spot| spot.takes("table0", Self::table0_bytes(self.groups), 16))?;
        self.table1.map_or(Ok(()), |spot| spot.takes("table1", Self::table1_bytes(self.groups), 16))?;
        self.table2.map_or(Ok(()), |spot| spot.takes("table2", Self::table2_bytes(self.groups), 16))?;
        self.table3.map_or(Ok(()), |spot| spot.takes("table3", Self::table3_bytes(self.groups), 16))?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            Some((Use::InOut, "inbox", self.inbox.first(Self::inbox_bytes(self.groups)))),
            Some((Use::InOut, "counts", self.counts.first(Self::counts_bytes()))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.groups)))),
            self.table0.map(|spot| (Use::InOut, "table0", spot.first(Self::table0_bytes(self.groups)))),
            self.table1.map(|spot| (Use::InOut, "table1", spot.first(Self::table1_bytes(self.groups)))),
            self.table2.map(|spot| (Use::InOut, "table2", spot.first(Self::table2_bytes(self.groups)))),
            self.table3.map(|spot| (Use::InOut, "table3", spot.first(Self::table3_bytes(self.groups)))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            Some((Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes()))),
            Some((Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightContend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightContend {
            status: ground.address(self.status)?,
            rank: self.rank,
            rows: self.rows,
            counts_chat: self.counts_chat,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            inbox: ground.address(self.inbox)?,
            counts: ground.address(self.counts)?,
            sums: ground.address(self.sums)?,
            table0: self.table0.map_or(Ok(0), |spot| ground.address(spot))?,
            table1: self.table1.map_or(Ok(0), |spot| ground.address(spot))?,
            table2: self.table2.map_or(Ok(0), |spot| ground.address(spot))?,
            table3: self.table3.map_or(Ok(0), |spot| ground.address(spot))?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_contend)(&raw, queue) }, of.why)
    }
}

/// Select ascending top-512 places from 8-row mailbox (<= 524800 groups), with optional block remap
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightBest {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// 1..=524800
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [8], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [8], at a multiple of 16
    pub valid: Spot,
    /// read: i32 [rows][2048], at a multiple of 4; may be missing
    pub blocks: Option<Spot>,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail: Spot,
    /// written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawEightBest {
    status: u64,
    rows: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    blocks: u64,
    mail: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawEightBest>() == 64 && std::mem::offset_of!(RawEightBest, chosen) == 56);

impl EightBest {
    pub const NAME: &'static str = "attention_eight_best";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(8)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(8)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        range("groups", &[self.groups], 1..=524800)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.blocks.map_or(Ok(()), |spot| spot.takes("blocks", Self::blocks_bytes(self.rows), 4))?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            self.blocks.map(|spot| (Use::In, "blocks", spot.first(Self::blocks_bytes(self.rows)))),
            Some((Use::InOut, "mail", self.mail.first(Self::mail_bytes()))),
            Some((Use::Out, "chosen", self.chosen.first(Self::chosen_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightBest> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightBest {
            status: ground.address(self.status)?,
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            blocks: self.blocks.map_or(Ok(0), |spot| ground.address(spot))?,
            mail: ground.address(self.mail)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_best)(&raw, queue) }, of.why)
    }
}

/// Select ascending top-512 places from 8-row mailbox (> 524800 groups), with optional block remap
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightWide {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// 524801..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [8], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [8], at a multiple of 16
    pub valid: Spot,
    /// read: i32 [rows][2048], at a multiple of 4; may be missing
    pub blocks: Option<Spot>,
    /// read and written: u8 [262272], at a multiple of 16
    pub mail: Spot,
    /// written: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
}

#[repr(C)]
pub(crate) struct RawEightWide {
    status: u64,
    rows: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    blocks: u64,
    mail: u64,
    chosen: u64,
}
const _: () = assert!(size_of::<RawEightWide>() == 64 && std::mem::offset_of!(RawEightWide, chosen) == 56);

impl EightWide {
    pub const NAME: &'static str = "attention_eight_wide";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(8)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(8)])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(8, &[whole(262272)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        range("groups", &[self.groups], 524801..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.blocks.map_or(Ok(()), |spot| spot.takes("blocks", Self::blocks_bytes(self.rows), 4))?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes()))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes()))),
            self.blocks.map(|spot| (Use::In, "blocks", spot.first(Self::blocks_bytes(self.rows)))),
            Some((Use::InOut, "mail", self.mail.first(Self::mail_bytes()))),
            Some((Use::Out, "chosen", self.chosen.first(Self::chosen_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightWide> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightWide {
            status: ground.address(self.status)?,
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            blocks: self.blocks.map_or(Ok(0), |spot| ground.address(spot))?,
            mail: ground.address(self.mail)?,
            chosen: ground.address(self.chosen)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_wide)(&raw, queue) }, of.why)
    }
}

/// Layer 20 top-2048 block shortlist from eight_share tables, up to eight rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightShort {
    /// 1..=8
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// read: u64 [8], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [8], at a multiple of 16
    pub valid: Spot,
    /// read: u16 [8][up(groups, 512) / 4], at a multiple of 4
    pub fours: Spot,
    /// written: i32 [rows][2048], at a multiple of 4
    pub blocks: Spot,
}

#[repr(C)]
pub(crate) struct RawEightShort {
    rows: i32,
    groups: i32,
    positions: u64,
    valid: u64,
    fours: u64,
    blocks: u64,
}
const _: () = assert!(size_of::<RawEightShort>() == 40 && std::mem::offset_of!(RawEightShort, blocks) == 32);

impl EightShort {
    pub const NAME: &'static str = "attention_eight_short";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes() -> Option<u64> {
        bytes(64, &[whole(8)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes() -> Option<u64> {
        bytes(8, &[whole(8)])
    }

    /// So many bytes `fours` has; none if the numbers make no size.
    pub fn fours_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(8), over(up(whole(groups), whole(512)), whole(4))])
    }

    /// So many bytes `blocks` has; none if the numbers make no size.
    pub fn blocks_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.positions.takes("positions", Self::positions_bytes(), 8)?;
        self.valid.takes("valid", Self::valid_bytes(), 16)?;
        self.fours.takes("fours", Self::fours_bytes(self.groups), 4)?;
        self.blocks.takes("blocks", Self::blocks_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "positions", self.positions.first(Self::positions_bytes())),
            (Use::In, "valid", self.valid.first(Self::valid_bytes())),
            (Use::In, "fours", self.fours.first(Self::fours_bytes(self.groups))),
            (Use::Out, "blocks", self.blocks.first(Self::blocks_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightShort> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightShort {
            rows: self.rows,
            groups: self.groups,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            fours: ground.address(self.fours)?,
            blocks: ground.address(self.blocks)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_short)(&raw, queue) }, of.why)
    }
}

/// Both near (indexed=false) and indexed (indexed=true) clocks in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentClockBoth {
    /// 1..=6
    pub rows: i32,
    /// 0..=4091
    pub first: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// written: u64 [6], at a multiple of 8
    pub positions0: Spot,
    /// written: u8 [6], at a multiple of 16
    pub valid0: Spot,
    /// written: f32 [6][64], at a multiple of 4
    pub angles0: Spot,
    /// written: u64 [6], at a multiple of 8
    pub positions1: Spot,
    /// written: u8 [6], at a multiple of 16
    pub valid1: Spot,
    /// written: f32 [6][64], at a multiple of 4
    pub angles1: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentClockBoth {
    rows: i32,
    first: i32,
    meta: u64,
    positions0: u64,
    valid0: u64,
    angles0: u64,
    positions1: u64,
    valid1: u64,
    angles1: u64,
}
const _: () = assert!(size_of::<RawLatentClockBoth>() == 64 && std::mem::offset_of!(RawLatentClockBoth, angles1) == 56);

impl LatentClockBoth {
    pub const NAME: &'static str = "attention_latent_clock_both";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `positions0` has; none if the numbers make no size.
    pub fn positions0_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid0` has; none if the numbers make no size.
    pub fn valid0_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `angles0` has; none if the numbers make no size.
    pub fn angles0_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// So many bytes `positions1` has; none if the numbers make no size.
    pub fn positions1_bytes() -> Option<u64> {
        bytes(64, &[whole(6)])
    }

    /// So many bytes `valid1` has; none if the numbers make no size.
    pub fn valid1_bytes() -> Option<u64> {
        bytes(8, &[whole(6)])
    }

    /// So many bytes `angles1` has; none if the numbers make no size.
    pub fn angles1_bytes() -> Option<u64> {
        bytes(32, &[whole(6), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        range("first", &[self.first], 0..=4091)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.positions0.takes("positions0", Self::positions0_bytes(), 8)?;
        self.valid0.takes("valid0", Self::valid0_bytes(), 16)?;
        self.angles0.takes("angles0", Self::angles0_bytes(), 4)?;
        self.positions1.takes("positions1", Self::positions1_bytes(), 8)?;
        self.valid1.takes("valid1", Self::valid1_bytes(), 16)?;
        self.angles1.takes("angles1", Self::angles1_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::Out, "positions0", self.positions0.first(Self::positions0_bytes())),
            (Use::Out, "valid0", self.valid0.first(Self::valid0_bytes())),
            (Use::Out, "angles0", self.angles0.first(Self::angles0_bytes())),
            (Use::Out, "positions1", self.positions1.first(Self::positions1_bytes())),
            (Use::Out, "valid1", self.valid1.first(Self::valid1_bytes())),
            (Use::Out, "angles1", self.angles1.first(Self::angles1_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentClockBoth> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentClockBoth {
            rows: self.rows,
            first: self.first,
            meta: ground.address(self.meta)?,
            positions0: ground.address(self.positions0)?,
            valid0: ground.address(self.valid0)?,
            angles0: ground.address(self.angles0)?,
            positions1: ground.address(self.positions1)?,
            valid1: ground.address(self.valid1)?,
            angles1: ground.address(self.angles1)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_clock_both)(&raw, queue) }, of.why)
    }
}

/// Paired round key compressor: latent_reset + latent_pair + latent_append in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentCompressPair {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u16 [64][2][8][2][320][8], at a multiple of 16
    pub matrix: Spot,
    /// read: f32 [512], at a multiple of 16
    pub norm: Spot,
    /// read: f32 [128], at a multiple of 16
    pub key_norm: Spot,
    /// read: f32 [8][4][16][32][4], at a multiple of 16
    pub wk: Spot,
    /// read and written: f32 [256][2][512], at a multiple of 16
    pub tails: Spot,
    /// read and written: u8 [groups][356], at a multiple of 16
    pub cache: Spot,
    /// work space: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
    /// work space: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// work space: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// work space: f32 [rows + 1][64], at a multiple of 4
    pub angles: Spot,
    /// work space: f32 [2][512], at a multiple of 16
    pub partial: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub compact: Spot,
    /// written: half [rows][128], at a multiple of 16
    pub turned: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentCompressPair {
    status: u64,
    rows: i32,
    groups: i32,
    meta: u64,
    hidden: u64,
    matrix: u64,
    norm: u64,
    key_norm: u64,
    wk: u64,
    tails: u64,
    cache: u64,
    state: u64,
    positions: u64,
    valid: u64,
    angles: u64,
    partial: u64,
    compact: u64,
    turned: u64,
}
const _: () = assert!(size_of::<RawLatentCompressPair>() == 136 && std::mem::offset_of!(RawLatentCompressPair, turned) == 128);

impl LatentCompressPair {
    pub const NAME: &'static str = "attention_latent_compress_pair";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(64), whole(2), whole(8), whole(2), whole(320), whole(8)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `key_norm` has; none if the numbers make no size.
    pub fn key_norm_bytes() -> Option<u64> {
        bytes(32, &[whole(128)])
    }

    /// So many bytes `wk` has; none if the numbers make no size.
    pub fn wk_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(4), whole(16), whole(32), whole(4)])
    }

    /// So many bytes `tails` has; none if the numbers make no size.
    pub fn tails_bytes() -> Option<u64> {
        bytes(32, &[whole(256), whole(2), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(1)), whole(64)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes() -> Option<u64> {
        bytes(32, &[whole(2), whole(512)])
    }

    /// So many bytes `compact` has; none if the numbers make no size.
    pub fn compact_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `turned` has; none if the numbers make no size.
    pub fn turned_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.key_norm.takes("key_norm", Self::key_norm_bytes(), 16)?;
        self.wk.takes("wk", Self::wk_bytes(), 16)?;
        self.tails.takes("tails", Self::tails_bytes(), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.partial.takes("partial", Self::partial_bytes(), 16)?;
        self.compact.takes("compact", Self::compact_bytes(self.rows), 16)?;
        self.turned.takes("turned", Self::turned_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "key_norm", self.key_norm.first(Self::key_norm_bytes())),
            (Use::In, "wk", self.wk.first(Self::wk_bytes())),
            (Use::InOut, "tails", self.tails.first(Self::tails_bytes())),
            (Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.groups))),
            (Use::Work, "state", self.state.first(Self::state_bytes(self.rows))),
            (Use::Work, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::Work, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::Work, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::Work, "partial", self.partial.first(Self::partial_bytes())),
            (Use::Out, "compact", self.compact.first(Self::compact_bytes(self.rows))),
            (Use::Out, "turned", self.turned.first(Self::turned_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentCompressPair> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentCompressPair {
            status: ground.address(self.status)?,
            rows: self.rows,
            groups: self.groups,
            meta: ground.address(self.meta)?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            key_norm: ground.address(self.key_norm)?,
            wk: ground.address(self.wk)?,
            tails: ground.address(self.tails)?,
            cache: ground.address(self.cache)?,
            state: ground.address(self.state)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            partial: ground.address(self.partial)?,
            compact: ground.address(self.compact)?,
            turned: ground.address(self.turned)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_compress_pair)(&raw, queue) }, of.why)
    }
}

/// Single round key compressor: latent_reset + latent_single + latent_append in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentCompressSingle {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [512][5120], at a multiple of 16
    pub matrix: Spot,
    /// read: f32 [512], at a multiple of 16
    pub norm: Spot,
    /// read: f32 [128], at a multiple of 16
    pub key_norm: Spot,
    /// read: f32 [8][4][16][32][4], at a multiple of 16
    pub wk: Spot,
    /// read and written: u8 [groups][356], at a multiple of 16
    pub cache: Spot,
    /// work space: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
    /// work space: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// work space: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// work space: f32 [rows + 1][64], at a multiple of 4
    pub angles: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub compact: Spot,
    /// written: half [rows][128], at a multiple of 16
    pub turned: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentCompressSingle {
    status: u64,
    rows: i32,
    groups: i32,
    meta: u64,
    hidden: u64,
    matrix: u64,
    norm: u64,
    key_norm: u64,
    wk: u64,
    cache: u64,
    state: u64,
    positions: u64,
    valid: u64,
    angles: u64,
    compact: u64,
    turned: u64,
}
const _: () = assert!(size_of::<RawLatentCompressSingle>() == 120 && std::mem::offset_of!(RawLatentCompressSingle, turned) == 112);

impl LatentCompressSingle {
    pub const NAME: &'static str = "attention_latent_compress_single";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(5120)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `key_norm` has; none if the numbers make no size.
    pub fn key_norm_bytes() -> Option<u64> {
        bytes(32, &[whole(128)])
    }

    /// So many bytes `wk` has; none if the numbers make no size.
    pub fn wk_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(4), whole(16), whole(32), whole(4)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(whole(rows), whole(1)), whole(64)])
    }

    /// So many bytes `compact` has; none if the numbers make no size.
    pub fn compact_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `turned` has; none if the numbers make no size.
    pub fn turned_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.key_norm.takes("key_norm", Self::key_norm_bytes(), 16)?;
        self.wk.takes("wk", Self::wk_bytes(), 16)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 16)?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.compact.takes("compact", Self::compact_bytes(self.rows), 16)?;
        self.turned.takes("turned", Self::turned_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "key_norm", self.key_norm.first(Self::key_norm_bytes())),
            (Use::In, "wk", self.wk.first(Self::wk_bytes())),
            (Use::InOut, "cache", self.cache.first(Self::cache_bytes(self.groups))),
            (Use::Work, "state", self.state.first(Self::state_bytes(self.rows))),
            (Use::Work, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::Work, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::Work, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::Out, "compact", self.compact.first(Self::compact_bytes(self.rows))),
            (Use::Out, "turned", self.turned.first(Self::turned_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentCompressSingle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentCompressSingle {
            status: ground.address(self.status)?,
            rows: self.rows,
            groups: self.groups,
            meta: ground.address(self.meta)?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            key_norm: ground.address(self.key_norm)?,
            wk: ground.address(self.wk)?,
            cache: ground.address(self.cache)?,
            state: ground.address(self.state)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            compact: ground.address(self.compact)?,
            turned: ground.address(self.turned)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_compress_single)(&raw, queue) }, of.why)
    }
}

/// Multi-chat paired round key compressor (1..=4 chats, 1..=8 rows) in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightCompressPair {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// 0..=8
    pub counts: [i32; 4],
    /// 1..=1048576
    pub groups: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta1: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: u16 [64][2][8][2][320][8], at a multiple of 16
    pub matrix: Spot,
    /// read: f32 [512], at a multiple of 16
    pub norm: Spot,
    /// read: f32 [128], at a multiple of 16
    pub key_norm: Spot,
    /// read: f32 [8][4][16][32][4], at a multiple of 16
    pub wk: Spot,
    /// read and written: f32 [256][2][512], at a multiple of 16
    pub tails0: Spot,
    /// read and written: f32 [256][2][512], at a multiple of 16; may be missing
    pub tails1: Option<Spot>,
    /// read and written: f32 [256][2][512], at a multiple of 16; may be missing
    pub tails2: Option<Spot>,
    /// read and written: f32 [256][2][512], at a multiple of 16; may be missing
    pub tails3: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16
    pub cache0: Spot,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub cache1: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub cache2: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub cache3: Option<Spot>,
    /// work space: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
    /// work space: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// work space: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// work space: f32 [4][9][64], at a multiple of 4
    pub angles: Spot,
    /// work space: f32 [4][2][512], at a multiple of 16
    pub partial: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub compact: Spot,
    /// written: half [rows][128], at a multiple of 16
    pub turned: Spot,
}

#[repr(C)]
pub(crate) struct RawEightCompressPair {
    status: u64,
    rows: i32,
    counts: [i32; 4],
    groups: i32,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    hidden: u64,
    matrix: u64,
    norm: u64,
    key_norm: u64,
    wk: u64,
    tails0: u64,
    tails1: u64,
    tails2: u64,
    tails3: u64,
    cache0: u64,
    cache1: u64,
    cache2: u64,
    cache3: u64,
    state: u64,
    positions: u64,
    valid: u64,
    angles: u64,
    partial: u64,
    compact: u64,
    turned: u64,
}
const _: () = assert!(size_of::<RawEightCompressPair>() == 224 && std::mem::offset_of!(RawEightCompressPair, turned) == 216);

impl EightCompressPair {
    pub const NAME: &'static str = "attention_eight_compress_pair";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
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

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(64), whole(2), whole(8), whole(2), whole(320), whole(8)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `key_norm` has; none if the numbers make no size.
    pub fn key_norm_bytes() -> Option<u64> {
        bytes(32, &[whole(128)])
    }

    /// So many bytes `wk` has; none if the numbers make no size.
    pub fn wk_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(4), whole(16), whole(32), whole(4)])
    }

    /// So many bytes `tails0` has; none if the numbers make no size.
    pub fn tails0_bytes() -> Option<u64> {
        bytes(32, &[whole(256), whole(2), whole(512)])
    }

    /// So many bytes `tails1` has; none if the numbers make no size.
    pub fn tails1_bytes() -> Option<u64> {
        bytes(32, &[whole(256), whole(2), whole(512)])
    }

    /// So many bytes `tails2` has; none if the numbers make no size.
    pub fn tails2_bytes() -> Option<u64> {
        bytes(32, &[whole(256), whole(2), whole(512)])
    }

    /// So many bytes `tails3` has; none if the numbers make no size.
    pub fn tails3_bytes() -> Option<u64> {
        bytes(32, &[whole(256), whole(2), whole(512)])
    }

    /// So many bytes `cache0` has; none if the numbers make no size.
    pub fn cache0_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `cache1` has; none if the numbers make no size.
    pub fn cache1_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `cache2` has; none if the numbers make no size.
    pub fn cache2_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `cache3` has; none if the numbers make no size.
    pub fn cache3_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(9), whole(64)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(2), whole(512)])
    }

    /// So many bytes `compact` has; none if the numbers make no size.
    pub fn compact_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `turned` has; none if the numbers make no size.
    pub fn turned_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        range("counts", &self.counts, 0..=8)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.map_or(Ok(()), |spot| spot.takes("meta1", Self::meta1_bytes(), 4))?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.key_norm.takes("key_norm", Self::key_norm_bytes(), 16)?;
        self.wk.takes("wk", Self::wk_bytes(), 16)?;
        self.tails0.takes("tails0", Self::tails0_bytes(), 16)?;
        self.tails1.map_or(Ok(()), |spot| spot.takes("tails1", Self::tails1_bytes(), 16))?;
        self.tails2.map_or(Ok(()), |spot| spot.takes("tails2", Self::tails2_bytes(), 16))?;
        self.tails3.map_or(Ok(()), |spot| spot.takes("tails3", Self::tails3_bytes(), 16))?;
        self.cache0.takes("cache0", Self::cache0_bytes(self.groups), 16)?;
        self.cache1.map_or(Ok(()), |spot| spot.takes("cache1", Self::cache1_bytes(self.groups), 16))?;
        self.cache2.map_or(Ok(()), |spot| spot.takes("cache2", Self::cache2_bytes(self.groups), 16))?;
        self.cache3.map_or(Ok(()), |spot| spot.takes("cache3", Self::cache3_bytes(self.groups), 16))?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(), 4)?;
        self.partial.takes("partial", Self::partial_bytes(), 16)?;
        self.compact.takes("compact", Self::compact_bytes(self.rows), 16)?;
        self.turned.takes("turned", Self::turned_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            self.meta1.map(|spot| (Use::In, "meta1", spot.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "key_norm", self.key_norm.first(Self::key_norm_bytes()))),
            Some((Use::In, "wk", self.wk.first(Self::wk_bytes()))),
            Some((Use::InOut, "tails0", self.tails0.first(Self::tails0_bytes()))),
            self.tails1.map(|spot| (Use::InOut, "tails1", spot.first(Self::tails1_bytes()))),
            self.tails2.map(|spot| (Use::InOut, "tails2", spot.first(Self::tails2_bytes()))),
            self.tails3.map(|spot| (Use::InOut, "tails3", spot.first(Self::tails3_bytes()))),
            Some((Use::InOut, "cache0", self.cache0.first(Self::cache0_bytes(self.groups)))),
            self.cache1.map(|spot| (Use::InOut, "cache1", spot.first(Self::cache1_bytes(self.groups)))),
            self.cache2.map(|spot| (Use::InOut, "cache2", spot.first(Self::cache2_bytes(self.groups)))),
            self.cache3.map(|spot| (Use::InOut, "cache3", spot.first(Self::cache3_bytes(self.groups)))),
            Some((Use::Work, "state", self.state.first(Self::state_bytes(self.rows)))),
            Some((Use::Work, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::Work, "valid", self.valid.first(Self::valid_bytes(self.rows)))),
            Some((Use::Work, "angles", self.angles.first(Self::angles_bytes()))),
            Some((Use::Work, "partial", self.partial.first(Self::partial_bytes()))),
            Some((Use::Out, "compact", self.compact.first(Self::compact_bytes(self.rows)))),
            Some((Use::Out, "turned", self.turned.first(Self::turned_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightCompressPair> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightCompressPair {
            status: ground.address(self.status)?,
            rows: self.rows,
            counts: self.counts,
            groups: self.groups,
            meta0: ground.address(self.meta0)?,
            meta1: self.meta1.map_or(Ok(0), |spot| ground.address(spot))?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            key_norm: ground.address(self.key_norm)?,
            wk: ground.address(self.wk)?,
            tails0: ground.address(self.tails0)?,
            tails1: self.tails1.map_or(Ok(0), |spot| ground.address(spot))?,
            tails2: self.tails2.map_or(Ok(0), |spot| ground.address(spot))?,
            tails3: self.tails3.map_or(Ok(0), |spot| ground.address(spot))?,
            cache0: ground.address(self.cache0)?,
            cache1: self.cache1.map_or(Ok(0), |spot| ground.address(spot))?,
            cache2: self.cache2.map_or(Ok(0), |spot| ground.address(spot))?,
            cache3: self.cache3.map_or(Ok(0), |spot| ground.address(spot))?,
            state: ground.address(self.state)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            partial: ground.address(self.partial)?,
            compact: ground.address(self.compact)?,
            turned: ground.address(self.turned)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_compress_pair)(&raw, queue) }, of.why)
    }
}

/// Multi-chat single round key compressor (1..=4 chats, 1..=8 rows) in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EightCompressSingle {
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
    /// 1..=8
    pub rows: i32,
    /// 0..=8
    pub counts: [i32; 4],
    /// 1..=1048576
    pub groups: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta1: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [512][5120], at a multiple of 16
    pub matrix: Spot,
    /// read: f32 [512], at a multiple of 16
    pub norm: Spot,
    /// read: f32 [128], at a multiple of 16
    pub key_norm: Spot,
    /// read: f32 [8][4][16][32][4], at a multiple of 16
    pub wk: Spot,
    /// read and written: u8 [groups][356], at a multiple of 16
    pub cache0: Spot,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub cache1: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub cache2: Option<Spot>,
    /// read and written: u8 [groups][356], at a multiple of 16; may be missing
    pub cache3: Option<Spot>,
    /// work space: u8 [up(rows, 6) / 6][26144], at a multiple of 16
    pub state: Spot,
    /// work space: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// work space: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// work space: f32 [4][9][64], at a multiple of 4
    pub angles: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub compact: Spot,
    /// written: half [rows][128], at a multiple of 16
    pub turned: Spot,
}

#[repr(C)]
pub(crate) struct RawEightCompressSingle {
    status: u64,
    rows: i32,
    counts: [i32; 4],
    groups: i32,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    hidden: u64,
    matrix: u64,
    norm: u64,
    key_norm: u64,
    wk: u64,
    cache0: u64,
    cache1: u64,
    cache2: u64,
    cache3: u64,
    state: u64,
    positions: u64,
    valid: u64,
    angles: u64,
    compact: u64,
    turned: u64,
}
const _: () = assert!(size_of::<RawEightCompressSingle>() == 184 && std::mem::offset_of!(RawEightCompressSingle, turned) == 176);

impl EightCompressSingle {
    pub const NAME: &'static str = "attention_eight_compress_single";

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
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

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(5120)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `key_norm` has; none if the numbers make no size.
    pub fn key_norm_bytes() -> Option<u64> {
        bytes(32, &[whole(128)])
    }

    /// So many bytes `wk` has; none if the numbers make no size.
    pub fn wk_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(4), whole(16), whole(32), whole(4)])
    }

    /// So many bytes `cache0` has; none if the numbers make no size.
    pub fn cache0_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `cache1` has; none if the numbers make no size.
    pub fn cache1_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `cache2` has; none if the numbers make no size.
    pub fn cache2_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `cache3` has; none if the numbers make no size.
    pub fn cache3_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[over(up(whole(rows), whole(6)), whole(6)), whole(26144)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(9), whole(64)])
    }

    /// So many bytes `compact` has; none if the numbers make no size.
    pub fn compact_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `turned` has; none if the numbers make no size.
    pub fn turned_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.status.takes("status", Self::status_bytes(), 4)?;
        range("rows", &[self.rows], 1..=8)?;
        range("counts", &self.counts, 0..=8)?;
        range("groups", &[self.groups], 1..=1048576)?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.map_or(Ok(()), |spot| spot.takes("meta1", Self::meta1_bytes(), 4))?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.key_norm.takes("key_norm", Self::key_norm_bytes(), 16)?;
        self.wk.takes("wk", Self::wk_bytes(), 16)?;
        self.cache0.takes("cache0", Self::cache0_bytes(self.groups), 16)?;
        self.cache1.map_or(Ok(()), |spot| spot.takes("cache1", Self::cache1_bytes(self.groups), 16))?;
        self.cache2.map_or(Ok(()), |spot| spot.takes("cache2", Self::cache2_bytes(self.groups), 16))?;
        self.cache3.map_or(Ok(()), |spot| spot.takes("cache3", Self::cache3_bytes(self.groups), 16))?;
        self.state.takes("state", Self::state_bytes(self.rows), 16)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(), 4)?;
        self.compact.takes("compact", Self::compact_bytes(self.rows), 16)?;
        self.turned.takes("turned", Self::turned_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "status", self.status.first(Self::status_bytes()))),
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            self.meta1.map(|spot| (Use::In, "meta1", spot.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "key_norm", self.key_norm.first(Self::key_norm_bytes()))),
            Some((Use::In, "wk", self.wk.first(Self::wk_bytes()))),
            Some((Use::InOut, "cache0", self.cache0.first(Self::cache0_bytes(self.groups)))),
            self.cache1.map(|spot| (Use::InOut, "cache1", spot.first(Self::cache1_bytes(self.groups)))),
            self.cache2.map(|spot| (Use::InOut, "cache2", spot.first(Self::cache2_bytes(self.groups)))),
            self.cache3.map(|spot| (Use::InOut, "cache3", spot.first(Self::cache3_bytes(self.groups)))),
            Some((Use::Work, "state", self.state.first(Self::state_bytes(self.rows)))),
            Some((Use::Work, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::Work, "valid", self.valid.first(Self::valid_bytes(self.rows)))),
            Some((Use::Work, "angles", self.angles.first(Self::angles_bytes()))),
            Some((Use::Out, "compact", self.compact.first(Self::compact_bytes(self.rows)))),
            Some((Use::Out, "turned", self.turned.first(Self::turned_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEightCompressSingle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEightCompressSingle {
            status: ground.address(self.status)?,
            rows: self.rows,
            counts: self.counts,
            groups: self.groups,
            meta0: ground.address(self.meta0)?,
            meta1: self.meta1.map_or(Ok(0), |spot| ground.address(spot))?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            norm: ground.address(self.norm)?,
            key_norm: ground.address(self.key_norm)?,
            wk: ground.address(self.wk)?,
            cache0: ground.address(self.cache0)?,
            cache1: self.cache1.map_or(Ok(0), |spot| ground.address(spot))?,
            cache2: self.cache2.map_or(Ok(0), |spot| ground.address(spot))?,
            cache3: self.cache3.map_or(Ok(0), |spot| ground.address(spot))?,
            state: ground.address(self.state)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            compact: ground.address(self.compact)?,
            turned: ground.address(self.turned)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.eight_compress_single)(&raw, queue) }, of.why)
    }
}

/// Eight-bit codes to halves for the joined query and window projection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPrompt8 {
    /// read: u8 [1280][5120], at a multiple of 16
    pub codes0: Spot,
    /// read: half [1280][160][2], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [512][5120], at a multiple of 16
    pub codes1: Spot,
    /// read: half [512][160][2], at a multiple of 16
    pub scale1: Spot,
    /// written: half [5120][1792], at a multiple of 4
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPrompt8 {
    codes0: u64,
    scale0: u64,
    codes1: u64,
    scale1: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentPrompt8>() == 40 && std::mem::offset_of!(RawLatentPrompt8, output) == 32);

impl LatentPrompt8 {
    pub const NAME: &'static str = "attention_latent_prompt8";

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes() -> Option<u64> {
        bytes(8, &[whole(1280), whole(5120)])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes() -> Option<u64> {
        bytes(16, &[whole(1280), whole(160), whole(2)])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes() -> Option<u64> {
        bytes(8, &[whole(512), whole(5120)])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(160), whole(2)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(5120), whole(1792)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.codes0.takes("codes0", Self::codes0_bytes(), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(), 16)?;
        self.codes1.takes("codes1", Self::codes1_bytes(), 16)?;
        self.scale1.takes("scale1", Self::scale1_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes0", self.codes0.first(Self::codes0_bytes())),
            (Use::In, "scale0", self.scale0.first(Self::scale0_bytes())),
            (Use::In, "codes1", self.codes1.first(Self::codes1_bytes())),
            (Use::In, "scale1", self.scale1.first(Self::scale1_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPrompt8> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPrompt8 {
            codes0: ground.address(self.codes0)?,
            scale0: ground.address(self.scale0)?,
            codes1: ground.address(self.codes1)?,
            scale1: ground.address(self.scale1)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt8)(&raw, queue) }, of.why)
    }
}

/// Five-bit codes to halves for one matrix or two adjacent ones
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPrompt5 {
    /// 128..=6144. multiple of 128
    pub width: i32,
    /// 32..=8192. multiple of 32
    pub columns: i32,
    /// 1..=2
    pub parts: i32,
    /// read: u8 [columns][width / 2], at a multiple of 16
    pub codes0: Spot,
    /// read: u8 [columns][width / 8], at a multiple of 16
    pub high0: Spot,
    /// read: u8 [columns][width / 8], at a multiple of 16
    pub scale0: Spot,
    /// read: u8 [columns][width / 2], at a multiple of 16; may be missing
    pub codes1: Option<Spot>,
    /// read: u8 [columns][width / 8], at a multiple of 16; may be missing
    pub high1: Option<Spot>,
    /// read: u8 [columns][width / 8], at a multiple of 16; may be missing
    pub scale1: Option<Spot>,
    /// written: half [width][parts][columns], at a multiple of 4
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPrompt5 {
    width: i32,
    columns: i32,
    parts: i32,
    codes0: u64,
    high0: u64,
    scale0: u64,
    codes1: u64,
    high1: u64,
    scale1: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentPrompt5>() == 72 && std::mem::offset_of!(RawLatentPrompt5, output) == 64);

impl LatentPrompt5 {
    pub const NAME: &'static str = "attention_latent_prompt5";

    /// So many bytes `codes0` has; none if the numbers make no size.
    pub fn codes0_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(2))])
    }

    /// So many bytes `high0` has; none if the numbers make no size.
    pub fn high0_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(8))])
    }

    /// So many bytes `scale0` has; none if the numbers make no size.
    pub fn scale0_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(8))])
    }

    /// So many bytes `codes1` has; none if the numbers make no size.
    pub fn codes1_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(2))])
    }

    /// So many bytes `high1` has; none if the numbers make no size.
    pub fn high1_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(8))])
    }

    /// So many bytes `scale1` has; none if the numbers make no size.
    pub fn scale1_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(8))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(width: i32, parts: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(width), whole(parts), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("width", &[self.width], 128..=6144)?;
        range("columns", &[self.columns], 32..=8192)?;
        range("parts", &[self.parts], 1..=2)?;
        self.codes0.takes("codes0", Self::codes0_bytes(self.columns, self.width), 16)?;
        self.high0.takes("high0", Self::high0_bytes(self.columns, self.width), 16)?;
        self.scale0.takes("scale0", Self::scale0_bytes(self.columns, self.width), 16)?;
        self.codes1.map_or(Ok(()), |spot| spot.takes("codes1", Self::codes1_bytes(self.columns, self.width), 16))?;
        self.high1.map_or(Ok(()), |spot| spot.takes("high1", Self::high1_bytes(self.columns, self.width), 16))?;
        self.scale1.map_or(Ok(()), |spot| spot.takes("scale1", Self::scale1_bytes(self.columns, self.width), 16))?;
        self.output.takes("output", Self::output_bytes(self.width, self.parts, self.columns), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "codes0", self.codes0.first(Self::codes0_bytes(self.columns, self.width)))),
            Some((Use::In, "high0", self.high0.first(Self::high0_bytes(self.columns, self.width)))),
            Some((Use::In, "scale0", self.scale0.first(Self::scale0_bytes(self.columns, self.width)))),
            self.codes1.map(|spot| (Use::In, "codes1", spot.first(Self::codes1_bytes(self.columns, self.width)))),
            self.high1.map(|spot| (Use::In, "high1", spot.first(Self::high1_bytes(self.columns, self.width)))),
            self.scale1.map(|spot| (Use::In, "scale1", spot.first(Self::scale1_bytes(self.columns, self.width)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.width, self.parts, self.columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPrompt5> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPrompt5 {
            width: self.width,
            columns: self.columns,
            parts: self.parts,
            codes0: ground.address(self.codes0)?,
            high0: ground.address(self.high0)?,
            scale0: ground.address(self.scale0)?,
            codes1: self.codes1.map_or(Ok(0), |spot| ground.address(spot))?,
            high1: self.high1.map_or(Ok(0), |spot| ground.address(spot))?,
            scale1: self.scale1.map_or(Ok(0), |spot| ground.address(spot))?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt5)(&raw, queue) }, of.why)
    }
}

/// Local query and gate heads, one KV pair and the four complete index queries and key
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexedProject {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [9856][2048], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][(8192 / cards) + 1152], at a multiple of 16
    pub projected: Spot,
}

#[repr(C)]
pub(crate) struct RawIndexedProject {
    rank: i32,
    cards: i32,
    rows: i32,
    hidden: u64,
    matrix: u64,
    projected: u64,
}
const _: () = assert!(size_of::<RawIndexedProject>() == 40 && std::mem::offset_of!(RawIndexedProject, projected) == 32);

impl IndexedProject {
    pub const NAME: &'static str = "attention_indexed_project";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(9856), whole(2048)])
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawIndexedProject> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawIndexedProject {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            projected: ground.address(self.projected)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.indexed_project)(&raw, queue) }, of.why)
    }
}

/// Causal QSA over local heads and one KV head
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexedPart {
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub rows: i32,
    /// 1..=8
    pub keep: i32,
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// read: i32 [1], at a multiple of 4
    pub first: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub places: Spot,
    /// read: i32 [pages], at a multiple of 4
    pub table: Spot,
    /// read: half [rows][(8192 / cards) + 1152], at a multiple of 16
    pub projected: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: f32 [rows][2][64], at a multiple of 4
    pub angles: Spot,
    /// read: half [3][128], at a multiple of 16
    pub past: Spot,
    /// written: half [keep][3][128], at a multiple of 16
    pub history: Spot,
    /// read and written: half [slots][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [slots / 4][128], at a multiple of 16
    pub index: Spot,
    /// work space: f32 [rows][slots / 4], at a multiple of 4
    pub scores: Spot,
    /// work space: i32 [rows][512], at a multiple of 4
    pub chosen: Spot,
    /// work space: f32 [rows][4608], at a multiple of 4
    pub sums: Spot,
    /// written: half [rows][16 / cards][256], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawIndexedPart {
    cards: i32,
    rows: i32,
    keep: i32,
    pages: i32,
    slots: i32,
    first: u64,
    places: u64,
    table: u64,
    projected: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    angles: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    scores: u64,
    chosen: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawIndexedPart>() == 168 && std::mem::offset_of!(RawIndexedPart, output) == 160);

impl IndexedPart {
    pub const NAME: &'static str = "attention_indexed_part";

    /// So many bytes `first` has; none if the numbers make no size.
    pub fn first_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), plus(over(whole(8192), whole(cards)), whole(1152))])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2), whole(64)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[over(whole(slots), whole(4)), whole(128)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, slots: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(whole(slots), whole(4))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4608)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(16), whole(cards)), whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 1..=4096)?;
        range("keep", &[self.keep], 1..=8)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        self.first.takes("first", Self::first_bytes(), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots), 16)?;
        self.index.takes("index", Self::index_bytes(self.slots), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.slots), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 4)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "first", self.first.first(Self::first_bytes())),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.pages))),
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards))),
            (Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes())),
            (Use::In, "knorm", self.knorm.first(Self::knorm_bytes())),
            (Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes())),
            (Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::In, "past", self.past.first(Self::past_bytes())),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots))),
            (Use::InOut, "index", self.index.first(Self::index_bytes(self.slots))),
            (Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows, self.slots))),
            (Use::Work, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.cards))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawIndexedPart> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawIndexedPart {
            cards: self.cards,
            rows: self.rows,
            keep: self.keep,
            pages: self.pages,
            slots: self.slots,
            first: ground.address(self.first)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            projected: ground.address(self.projected)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            angles: ground.address(self.angles)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            scores: ground.address(self.scores)?,
            chosen: ground.address(self.chosen)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.indexed_part)(&raw, queue) }, of.why)
    }
}

/// All of a layer of heads that comes before its experts, for up to sixteen rows of up to eight chats on one of four cards, with the mixer behind it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenHeads {
    /// 0..=3
    pub rank: i32,
    /// 1..=16. one chat's stand together
    pub rows: i32,
    /// 1..=64. chats that the card has room for
    pub slots: i32,
    /// 0..=63. each chat's slot
    pub which: [i32; 8],
    /// 0..=8. each chat's rows; 0 behind the last one
    pub counts: [i32; 8],
    /// 16..=1048576. words that the cache has room for, a multiple of 16
    pub room: i32,
    /// 16..=67108864. bytes from a slot's letters to those of the next one; this and the next four are multiples of 16
    pub stride: i32,
    /// 0..=67108848. where in a slot's letters its first row's place in the chat stands, i32
    pub first: i32,
    /// 0..=67108848. each row's place in the cache, i32; -1 if what is there stays, -2 in a round that only warms up
    pub places: i32,
    /// 0..=67108848. each row's 32 cosines and 32 sines, then those of its group's first word, f32
    pub angles: i32,
    /// 0..=67108848. page of the chat -> page of the cache, i32
    pub table: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [1010944], at a multiple of 16
    pub post0: Spot,
    /// read and written: u8 [1010944], at a multiple of 16
    pub post1: Spot,
    /// read and written: u8 [1010944], at a multiple of 16
    pub post2: Spot,
    /// read and written: u8 [1010944], at a multiple of 16
    pub post3: Spot,
    /// read and written: u8 [4915712], at a multiple of 16. what the cards tell each other of the groups that a row far in its chat reads
    pub far0: Spot,
    /// read and written: u8 [4915712], at a multiple of 16
    pub far1: Spot,
    /// read and written: u8 [4915712], at a multiple of 16
    pub far2: Spot,
    /// read and written: u8 [4915712], at a multiple of 16
    pub far3: Spot,
    /// read and written: half [rows][2048], at a multiple of 16. taken by the projection, then given by the mixer
    pub hidden: Spot,
    /// read: half [9856][2048], at a multiple of 16
    pub matrix: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: u8 [slots][stride], at a multiple of 16
    pub letters: Spot,
    /// read: half [slots][3][128], at a multiple of 16. raw index keys of the words behind a chat's last whole group
    pub past: Spot,
    /// read and written: half [slots][8][3][128], at a multiple of 16. the same behind each row of this round
    pub history: Spot,
    /// read and written: half [room][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [room][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [room / 4][128], at a multiple of 16
    pub index: Spot,
    /// read: half [2048][4096], at a multiple of 16
    pub last: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub mix_norm: Spot,
    /// read: half [256][8192], at a multiple of 16
    pub mix_down: Spot,
    /// read: half [8192][256], at a multiple of 16
    pub mix_up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16; may be missing. if named, the mixer gives its rows here
    pub mixed: Option<Spot>,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// read and written: f32 [147664], at a multiple of 16
    pub mix_work: Spot,
    /// read and written: u32 [2228416], at a multiple of 16
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenHeads {
    rank: i32,
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    room: i32,
    stride: i32,
    first: i32,
    places: i32,
    angles: i32,
    table: i32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    far0: u64,
    far1: u64,
    far2: u64,
    far3: u64,
    hidden: u64,
    matrix: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    letters: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    last: u64,
    wide: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    mixed: u64,
    gains: u64,
    mix_work: u64,
    work: u64,
}
const _: () = assert!(size_of::<RawQwenHeads>() == 352 && std::mem::offset_of!(RawQwenHeads, work) == 344);

impl QwenHeads {
    pub const NAME: &'static str = "attention_qwen_heads";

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

    /// So many bytes `far0` has; none if the numbers make no size.
    pub fn far0_bytes() -> Option<u64> {
        bytes(8, &[whole(4915712)])
    }

    /// So many bytes `far1` has; none if the numbers make no size.
    pub fn far1_bytes() -> Option<u64> {
        bytes(8, &[whole(4915712)])
    }

    /// So many bytes `far2` has; none if the numbers make no size.
    pub fn far2_bytes() -> Option<u64> {
        bytes(8, &[whole(4915712)])
    }

    /// So many bytes `far3` has; none if the numbers make no size.
    pub fn far3_bytes() -> Option<u64> {
        bytes(8, &[whole(4915712)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(9856), whole(2048)])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `letters` has; none if the numbers make no size.
    pub fn letters_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(room: i32) -> Option<u64> {
        bytes(16, &[over(whole(room), whole(4)), whole(128)])
    }

    /// So many bytes `last` has; none if the numbers make no size.
    pub fn last_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(4096)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(32, &[whole(147664)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(2228416)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("room", &[self.room], 16..=1048576)?;
        range("stride", &[self.stride], 16..=67108864)?;
        range("first", &[self.first], 0..=67108848)?;
        range("places", &[self.places], 0..=67108848)?;
        range("angles", &[self.angles], 0..=67108848)?;
        range("table", &[self.table], 0..=67108848)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.far0.takes("far0", Self::far0_bytes(), 16)?;
        self.far1.takes("far1", Self::far1_bytes(), 16)?;
        self.far2.takes("far2", Self::far2_bytes(), 16)?;
        self.far3.takes("far3", Self::far3_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.letters.takes("letters", Self::letters_bytes(self.slots, self.stride), 16)?;
        self.past.takes("past", Self::past_bytes(self.slots), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.room), 16)?;
        self.values.takes("values", Self::values_bytes(self.room), 16)?;
        self.index.takes("index", Self::index_bytes(self.room), 16)?;
        self.last.takes("last", Self::last_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.mix_norm.takes("mix_norm", Self::mix_norm_bytes(), 16)?;
        self.mix_down.takes("mix_down", Self::mix_down_bytes(), 16)?;
        self.mix_up.takes("mix_up", Self::mix_up_bytes(), 16)?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mix_work.takes("mix_work", Self::mix_work_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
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
            Some((Use::InOut, "far0", self.far0.first(Self::far0_bytes()))),
            Some((Use::InOut, "far1", self.far1.first(Self::far1_bytes()))),
            Some((Use::InOut, "far2", self.far2.first(Self::far2_bytes()))),
            Some((Use::InOut, "far3", self.far3.first(Self::far3_bytes()))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes()))),
            Some((Use::In, "knorm", self.knorm.first(Self::knorm_bytes()))),
            Some((Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes()))),
            Some((Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes()))),
            Some((Use::In, "letters", self.letters.first(Self::letters_bytes(self.slots, self.stride)))),
            Some((Use::In, "past", self.past.first(Self::past_bytes(self.slots)))),
            Some((Use::InOut, "history", self.history.first(Self::history_bytes(self.slots)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.room)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.room)))),
            Some((Use::InOut, "index", self.index.first(Self::index_bytes(self.room)))),
            Some((Use::In, "last", self.last.first(Self::last_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "mix_norm", self.mix_norm.first(Self::mix_norm_bytes()))),
            Some((Use::In, "mix_down", self.mix_down.first(Self::mix_down_bytes()))),
            Some((Use::In, "mix_up", self.mix_up.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::InOut, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
            Some((Use::InOut, "work", self.work.first(Self::work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenHeads> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenHeads {
            rank: self.rank,
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            room: self.room,
            stride: self.stride,
            first: self.first,
            places: self.places,
            angles: self.angles,
            table: self.table,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            far0: ground.address(self.far0)?,
            far1: ground.address(self.far1)?,
            far2: ground.address(self.far2)?,
            far3: ground.address(self.far3)?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            letters: ground.address(self.letters)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            last: ground.address(self.last)?,
            wide: ground.address(self.wide)?,
            mix_norm: ground.address(self.mix_norm)?,
            mix_down: ground.address(self.mix_down)?,
            mix_up: ground.address(self.mix_up)?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: ground.address(self.gains)?,
            mix_work: ground.address(self.mix_work)?,
            work: ground.address(self.work)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_heads)(&raw, queue) }, of.why)
    }
}

/// All of a layer of heads that comes before its experts, for up to sixteen rows of up to eight chats on one card, with the mixer behind it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenHeadsOne {
    /// 1..=16. one chat's stand together
    pub rows: i32,
    /// 1..=64. chats that the card has room for
    pub slots: i32,
    /// 0..=63. each chat's slot
    pub which: [i32; 8],
    /// 0..=8. each chat's rows; 0 behind the last one
    pub counts: [i32; 8],
    /// 16..=524288. words that the cache has room for, a multiple of 16
    pub room: i32,
    /// 16..=67108864. bytes from a slot's letters to those of the next one; this and the next four are multiples of 16
    pub stride: i32,
    /// 0..=67108848. where in a slot's letters its first row's place in the chat stands, i32
    pub first: i32,
    /// 0..=67108848. each row's place in the cache, i32; -1 if what is there stays, -2 in a round that only warms up
    pub places: i32,
    /// 0..=67108848. each row's 32 cosines and 32 sines, then those of its group's first word, f32
    pub angles: i32,
    /// 0..=67108848. page of the chat -> page of the cache, i32
    pub table: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
    /// read and written: u8 [4375040], at a multiple of 16. ballot and double-buffered page choice for rows far in their chat
    pub far: Spot,
    /// read and written: half [rows][2048], at a multiple of 16. taken by the projection, then given by the mixer
    pub hidden: Spot,
    /// read: half [9856][2048], at a multiple of 16
    pub matrix: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: u8 [slots][stride], at a multiple of 16
    pub letters: Spot,
    /// read: half [slots][3][128], at a multiple of 16. raw index keys of the words behind a chat's last whole group
    pub past: Spot,
    /// read and written: half [slots][8][3][128], at a multiple of 16. the same behind each row of this round
    pub history: Spot,
    /// read and written: half [room][2][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [room][2][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [room / 4][128], at a multiple of 16
    pub index: Spot,
    /// read: half [2048][4096], at a multiple of 16
    pub last: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub mix_norm: Spot,
    /// read: half [256][8192], at a multiple of 16
    pub mix_down: Spot,
    /// read: half [8192][256], at a multiple of 16
    pub mix_up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16; may be missing. if named, the mixer gives its rows here
    pub mixed: Option<Spot>,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// read and written: f32 [590032], at a multiple of 16
    pub mix_work: Spot,
    /// read and written: u32 [6709440], at a multiple of 16
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenHeadsOne {
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    room: i32,
    stride: i32,
    first: i32,
    places: i32,
    angles: i32,
    table: i32,
    state: u64,
    post: u64,
    far: u64,
    hidden: u64,
    matrix: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    letters: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    last: u64,
    wide: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    mixed: u64,
    gains: u64,
    mix_work: u64,
    work: u64,
}
const _: () = assert!(size_of::<RawQwenHeadsOne>() == 296 && std::mem::offset_of!(RawQwenHeadsOne, work) == 288);

impl QwenHeadsOne {
    pub const NAME: &'static str = "attention_qwen_heads_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(419584)])
    }

    /// So many bytes `far` has; none if the numbers make no size.
    pub fn far_bytes() -> Option<u64> {
        bytes(8, &[whole(4375040)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(9856), whole(2048)])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `letters` has; none if the numbers make no size.
    pub fn letters_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(2), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(2), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(room: i32) -> Option<u64> {
        bytes(16, &[over(whole(room), whole(4)), whole(128)])
    }

    /// So many bytes `last` has; none if the numbers make no size.
    pub fn last_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(4096)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(32, &[whole(590032)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(6709440)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("room", &[self.room], 16..=524288)?;
        range("stride", &[self.stride], 16..=67108864)?;
        range("first", &[self.first], 0..=67108848)?;
        range("places", &[self.places], 0..=67108848)?;
        range("angles", &[self.angles], 0..=67108848)?;
        range("table", &[self.table], 0..=67108848)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.far.takes("far", Self::far_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.letters.takes("letters", Self::letters_bytes(self.slots, self.stride), 16)?;
        self.past.takes("past", Self::past_bytes(self.slots), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.room), 16)?;
        self.values.takes("values", Self::values_bytes(self.room), 16)?;
        self.index.takes("index", Self::index_bytes(self.room), 16)?;
        self.last.takes("last", Self::last_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.mix_norm.takes("mix_norm", Self::mix_norm_bytes(), 16)?;
        self.mix_down.takes("mix_down", Self::mix_down_bytes(), 16)?;
        self.mix_up.takes("mix_up", Self::mix_up_bytes(), 16)?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mix_work.takes("mix_work", Self::mix_work_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "post", self.post.first(Self::post_bytes()))),
            Some((Use::InOut, "far", self.far.first(Self::far_bytes()))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes()))),
            Some((Use::In, "knorm", self.knorm.first(Self::knorm_bytes()))),
            Some((Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes()))),
            Some((Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes()))),
            Some((Use::In, "letters", self.letters.first(Self::letters_bytes(self.slots, self.stride)))),
            Some((Use::In, "past", self.past.first(Self::past_bytes(self.slots)))),
            Some((Use::InOut, "history", self.history.first(Self::history_bytes(self.slots)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.room)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.room)))),
            Some((Use::InOut, "index", self.index.first(Self::index_bytes(self.room)))),
            Some((Use::In, "last", self.last.first(Self::last_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "mix_norm", self.mix_norm.first(Self::mix_norm_bytes()))),
            Some((Use::In, "mix_down", self.mix_down.first(Self::mix_down_bytes()))),
            Some((Use::In, "mix_up", self.mix_up.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::InOut, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
            Some((Use::InOut, "work", self.work.first(Self::work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenHeadsOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenHeadsOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            room: self.room,
            stride: self.stride,
            first: self.first,
            places: self.places,
            angles: self.angles,
            table: self.table,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            far: ground.address(self.far)?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            letters: ground.address(self.letters)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            last: ground.address(self.last)?,
            wide: ground.address(self.wide)?,
            mix_norm: ground.address(self.mix_norm)?,
            mix_down: ground.address(self.mix_down)?,
            mix_up: ground.address(self.mix_up)?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: ground.address(self.gains)?,
            mix_work: ground.address(self.mix_work)?,
            work: ground.address(self.work)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_heads_one)(&raw, queue) }, of.why)
    }
}

/// All of a layer of heads that comes before its experts, with twelve-bit projection, output and mixer weights, for up to sixteen rows of up to eight chats on one card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenHeadsTwelveOne {
    /// 1..=16
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=8
    pub counts: [i32; 8],
    /// 16..=524288
    pub room: i32,
    /// 16..=67108864
    pub stride: i32,
    /// 0..=67108848
    pub first: i32,
    /// 0..=67108848
    pub places: i32,
    /// 0..=67108848
    pub angles: i32,
    /// 0..=67108848
    pub table: i32,
    /// 2^(by - 3) for matrix, last, mix_down, mix_up
    pub scale: [f32; 4],
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
    /// read and written: u8 [4375040], at a multiple of 16
    pub far: Spot,
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [30277632], at a multiple of 16. 9856 x 2048 in twelve-bit units
    pub matrix: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: u8 [slots][stride], at a multiple of 16
    pub letters: Spot,
    /// read: half [slots][3][128], at a multiple of 16
    pub past: Spot,
    /// read and written: half [slots][8][3][128], at a multiple of 16
    pub history: Spot,
    /// read and written: half [room][2][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [room][2][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [room / 4][128], at a multiple of 16
    pub index: Spot,
    /// read: u8 [12582912], at a multiple of 16. 2048 x 4096 in twelve-bit units
    pub last: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub mix_norm: Spot,
    /// read: u8 [3145728], at a multiple of 16. 256 x 8192 in twelve-bit units
    pub mix_down: Spot,
    /// read: u8 [3145728], at a multiple of 16. 8192 x 256 in twelve-bit units
    pub mix_up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub mixed: Option<Spot>,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// read and written: f32 [590032], at a multiple of 16
    pub mix_work: Spot,
    /// read and written: u32 [6709440], at a multiple of 16
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenHeadsTwelveOne {
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    room: i32,
    stride: i32,
    first: i32,
    places: i32,
    angles: i32,
    table: i32,
    scale: [f32; 4],
    state: u64,
    post: u64,
    far: u64,
    hidden: u64,
    matrix: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    letters: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    last: u64,
    wide: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    mixed: u64,
    gains: u64,
    mix_work: u64,
    work: u64,
}
const _: () = assert!(size_of::<RawQwenHeadsTwelveOne>() == 312 && std::mem::offset_of!(RawQwenHeadsTwelveOne, work) == 304);

impl QwenHeadsTwelveOne {
    pub const NAME: &'static str = "attention_qwen_heads_twelve_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(419584)])
    }

    /// So many bytes `far` has; none if the numbers make no size.
    pub fn far_bytes() -> Option<u64> {
        bytes(8, &[whole(4375040)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(30277632)])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `letters` has; none if the numbers make no size.
    pub fn letters_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(2), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(2), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(room: i32) -> Option<u64> {
        bytes(16, &[over(whole(room), whole(4)), whole(128)])
    }

    /// So many bytes `last` has; none if the numbers make no size.
    pub fn last_bytes() -> Option<u64> {
        bytes(8, &[whole(12582912)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(32, &[whole(590032)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(6709440)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("room", &[self.room], 16..=524288)?;
        range("stride", &[self.stride], 16..=67108864)?;
        range("first", &[self.first], 0..=67108848)?;
        range("places", &[self.places], 0..=67108848)?;
        range("angles", &[self.angles], 0..=67108848)?;
        range("table", &[self.table], 0..=67108848)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.far.takes("far", Self::far_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.letters.takes("letters", Self::letters_bytes(self.slots, self.stride), 16)?;
        self.past.takes("past", Self::past_bytes(self.slots), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.room), 16)?;
        self.values.takes("values", Self::values_bytes(self.room), 16)?;
        self.index.takes("index", Self::index_bytes(self.room), 16)?;
        self.last.takes("last", Self::last_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.mix_norm.takes("mix_norm", Self::mix_norm_bytes(), 16)?;
        self.mix_down.takes("mix_down", Self::mix_down_bytes(), 16)?;
        self.mix_up.takes("mix_up", Self::mix_up_bytes(), 16)?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mix_work.takes("mix_work", Self::mix_work_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "post", self.post.first(Self::post_bytes()))),
            Some((Use::InOut, "far", self.far.first(Self::far_bytes()))),
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes()))),
            Some((Use::In, "knorm", self.knorm.first(Self::knorm_bytes()))),
            Some((Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes()))),
            Some((Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes()))),
            Some((Use::In, "letters", self.letters.first(Self::letters_bytes(self.slots, self.stride)))),
            Some((Use::In, "past", self.past.first(Self::past_bytes(self.slots)))),
            Some((Use::InOut, "history", self.history.first(Self::history_bytes(self.slots)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.room)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.room)))),
            Some((Use::InOut, "index", self.index.first(Self::index_bytes(self.room)))),
            Some((Use::In, "last", self.last.first(Self::last_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "mix_norm", self.mix_norm.first(Self::mix_norm_bytes()))),
            Some((Use::In, "mix_down", self.mix_down.first(Self::mix_down_bytes()))),
            Some((Use::In, "mix_up", self.mix_up.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::InOut, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
            Some((Use::InOut, "work", self.work.first(Self::work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenHeadsTwelveOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenHeadsTwelveOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            room: self.room,
            stride: self.stride,
            first: self.first,
            places: self.places,
            angles: self.angles,
            table: self.table,
            scale: self.scale,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            far: ground.address(self.far)?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            letters: ground.address(self.letters)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            last: ground.address(self.last)?,
            wide: ground.address(self.wide)?,
            mix_norm: ground.address(self.mix_norm)?,
            mix_down: ground.address(self.mix_down)?,
            mix_up: ground.address(self.mix_up)?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: ground.address(self.gains)?,
            mix_work: ground.address(self.mix_work)?,
            work: ground.address(self.work)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_heads_twelve_one)(&raw, queue) }, of.why)
    }
}

/// Wide one-card indexed attention and mixer for 1 to 64 rows (1..=8 chats), reading matrix, last and mixer once
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenHeadsWideOne {
    /// 1..=64
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=8
    pub counts: [i32; 8],
    /// 16..=524288
    pub room: i32,
    /// 16..=67108864
    pub stride: i32,
    /// 0..=67108848
    pub first: i32,
    /// 0..=67108848
    pub places: i32,
    /// 0..=67108848
    pub angles: i32,
    /// 0..=67108848
    pub table: i32,
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [9856][2048], at a multiple of 16
    pub matrix: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: u8 [slots][stride], at a multiple of 16
    pub letters: Spot,
    /// read: half [slots][3][128], at a multiple of 16
    pub past: Spot,
    /// read and written: half [slots][8][3][128], at a multiple of 16
    pub history: Spot,
    /// read and written: half [room][2][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [room][2][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [room / 4][128], at a multiple of 16
    pub index: Spot,
    /// read: half [2048][4096], at a multiple of 16
    pub last: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub mix_norm: Spot,
    /// read: half [256][8192], at a multiple of 16
    pub mix_down: Spot,
    /// read: half [8192][256], at a multiple of 16
    pub mix_up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub mixed: Option<Spot>,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// work space: u8 [38896384], at a multiple of 256
    pub work: Spot,
    /// work space: u8 [5015552], at a multiple of 256
    pub mix_work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenHeadsWideOne {
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    room: i32,
    stride: i32,
    first: i32,
    places: i32,
    angles: i32,
    table: i32,
    hidden: u64,
    matrix: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    letters: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    last: u64,
    wide: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    mixed: u64,
    gains: u64,
    work: u64,
    mix_work: u64,
}
const _: () = assert!(size_of::<RawQwenHeadsWideOne>() == 272 && std::mem::offset_of!(RawQwenHeadsWideOne, mix_work) == 264);

impl QwenHeadsWideOne {
    pub const NAME: &'static str = "attention_qwen_heads_wide_one";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(9856), whole(2048)])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `letters` has; none if the numbers make no size.
    pub fn letters_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(2), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(2), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(room: i32) -> Option<u64> {
        bytes(16, &[over(whole(room), whole(4)), whole(128)])
    }

    /// So many bytes `last` has; none if the numbers make no size.
    pub fn last_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(4096)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(38896384)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(8, &[whole(5015552)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("room", &[self.room], 16..=524288)?;
        range("stride", &[self.stride], 16..=67108864)?;
        range("first", &[self.first], 0..=67108848)?;
        range("places", &[self.places], 0..=67108848)?;
        range("angles", &[self.angles], 0..=67108848)?;
        range("table", &[self.table], 0..=67108848)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.letters.takes("letters", Self::letters_bytes(self.slots, self.stride), 16)?;
        self.past.takes("past", Self::past_bytes(self.slots), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.room), 16)?;
        self.values.takes("values", Self::values_bytes(self.room), 16)?;
        self.index.takes("index", Self::index_bytes(self.room), 16)?;
        self.last.takes("last", Self::last_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.mix_norm.takes("mix_norm", Self::mix_norm_bytes(), 16)?;
        self.mix_down.takes("mix_down", Self::mix_down_bytes(), 16)?;
        self.mix_up.takes("mix_up", Self::mix_up_bytes(), 16)?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.work.takes("work", Self::work_bytes(), 256)?;
        self.mix_work.takes("mix_work", Self::mix_work_bytes(), 256)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes()))),
            Some((Use::In, "knorm", self.knorm.first(Self::knorm_bytes()))),
            Some((Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes()))),
            Some((Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes()))),
            Some((Use::In, "letters", self.letters.first(Self::letters_bytes(self.slots, self.stride)))),
            Some((Use::In, "past", self.past.first(Self::past_bytes(self.slots)))),
            Some((Use::InOut, "history", self.history.first(Self::history_bytes(self.slots)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.room)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.room)))),
            Some((Use::InOut, "index", self.index.first(Self::index_bytes(self.room)))),
            Some((Use::In, "last", self.last.first(Self::last_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "mix_norm", self.mix_norm.first(Self::mix_norm_bytes()))),
            Some((Use::In, "mix_down", self.mix_down.first(Self::mix_down_bytes()))),
            Some((Use::In, "mix_up", self.mix_up.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::Work, "work", self.work.first(Self::work_bytes()))),
            Some((Use::Work, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenHeadsWideOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenHeadsWideOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            room: self.room,
            stride: self.stride,
            first: self.first,
            places: self.places,
            angles: self.angles,
            table: self.table,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            letters: ground.address(self.letters)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            last: ground.address(self.last)?,
            wide: ground.address(self.wide)?,
            mix_norm: ground.address(self.mix_norm)?,
            mix_down: ground.address(self.mix_down)?,
            mix_up: ground.address(self.mix_up)?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: ground.address(self.gains)?,
            work: ground.address(self.work)?,
            mix_work: ground.address(self.mix_work)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_heads_wide_one)(&raw, queue) }, of.why)
    }
}

/// Wide one-card indexed attention and mixer for 1 to 64 rows (1..=8 chats) with twelve-bit projection, output and mixer weights
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenHeadsWideTwelveOne {
    /// 1..=64
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=8
    pub counts: [i32; 8],
    /// 16..=524288
    pub room: i32,
    /// 16..=67108864
    pub stride: i32,
    /// 0..=67108848
    pub first: i32,
    /// 0..=67108848
    pub places: i32,
    /// 0..=67108848
    pub angles: i32,
    /// 0..=67108848
    pub table: i32,
    /// 2^(by - 3) for matrix, last, mix_down, mix_up
    pub scale: [f32; 4],
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [30277632], at a multiple of 16. 9856 x 2048 in twelve-bit units
    pub matrix: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: u8 [slots][stride], at a multiple of 16
    pub letters: Spot,
    /// read: half [slots][3][128], at a multiple of 16
    pub past: Spot,
    /// read and written: half [slots][8][3][128], at a multiple of 16
    pub history: Spot,
    /// read and written: half [room][2][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [room][2][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [room / 4][128], at a multiple of 16
    pub index: Spot,
    /// read: u8 [12582912], at a multiple of 16. 2048 x 4096 in twelve-bit units
    pub last: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub mix_norm: Spot,
    /// read: u8 [3145728], at a multiple of 16. 256 x 8192 in twelve-bit units
    pub mix_down: Spot,
    /// read: u8 [3145728], at a multiple of 16. 8192 x 256 in twelve-bit units
    pub mix_up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub mix_block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16; may be missing
    pub mixed: Option<Spot>,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// work space: u8 [38896384], at a multiple of 256
    pub work: Spot,
    /// work space: u8 [5015552], at a multiple of 256
    pub mix_work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenHeadsWideTwelveOne {
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    room: i32,
    stride: i32,
    first: i32,
    places: i32,
    angles: i32,
    table: i32,
    scale: [f32; 4],
    hidden: u64,
    matrix: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    letters: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    last: u64,
    wide: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    mixed: u64,
    gains: u64,
    work: u64,
    mix_work: u64,
}
const _: () = assert!(size_of::<RawQwenHeadsWideTwelveOne>() == 288 && std::mem::offset_of!(RawQwenHeadsWideTwelveOne, mix_work) == 280);

impl QwenHeadsWideTwelveOne {
    pub const NAME: &'static str = "attention_qwen_heads_wide_twelve_one";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(30277632)])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `letters` has; none if the numbers make no size.
    pub fn letters_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(2), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(room: i32) -> Option<u64> {
        bytes(16, &[whole(room), whole(2), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(room: i32) -> Option<u64> {
        bytes(16, &[over(whole(room), whole(4)), whole(128)])
    }

    /// So many bytes `last` has; none if the numbers make no size.
    pub fn last_bytes() -> Option<u64> {
        bytes(8, &[whole(12582912)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(38896384)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(8, &[whole(5015552)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("room", &[self.room], 16..=524288)?;
        range("stride", &[self.stride], 16..=67108864)?;
        range("first", &[self.first], 0..=67108848)?;
        range("places", &[self.places], 0..=67108848)?;
        range("angles", &[self.angles], 0..=67108848)?;
        range("table", &[self.table], 0..=67108848)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.letters.takes("letters", Self::letters_bytes(self.slots, self.stride), 16)?;
        self.past.takes("past", Self::past_bytes(self.slots), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.room), 16)?;
        self.values.takes("values", Self::values_bytes(self.room), 16)?;
        self.index.takes("index", Self::index_bytes(self.room), 16)?;
        self.last.takes("last", Self::last_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.mix_norm.takes("mix_norm", Self::mix_norm_bytes(), 16)?;
        self.mix_down.takes("mix_down", Self::mix_down_bytes(), 16)?;
        self.mix_up.takes("mix_up", Self::mix_up_bytes(), 16)?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.work.takes("work", Self::work_bytes(), 256)?;
        self.mix_work.takes("mix_work", Self::mix_work_bytes(), 256)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes()))),
            Some((Use::In, "knorm", self.knorm.first(Self::knorm_bytes()))),
            Some((Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes()))),
            Some((Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes()))),
            Some((Use::In, "letters", self.letters.first(Self::letters_bytes(self.slots, self.stride)))),
            Some((Use::In, "past", self.past.first(Self::past_bytes(self.slots)))),
            Some((Use::InOut, "history", self.history.first(Self::history_bytes(self.slots)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.room)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.room)))),
            Some((Use::InOut, "index", self.index.first(Self::index_bytes(self.room)))),
            Some((Use::In, "last", self.last.first(Self::last_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "mix_norm", self.mix_norm.first(Self::mix_norm_bytes()))),
            Some((Use::In, "mix_down", self.mix_down.first(Self::mix_down_bytes()))),
            Some((Use::In, "mix_up", self.mix_up.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::Work, "work", self.work.first(Self::work_bytes()))),
            Some((Use::Work, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenHeadsWideTwelveOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenHeadsWideTwelveOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            room: self.room,
            stride: self.stride,
            first: self.first,
            places: self.places,
            angles: self.angles,
            table: self.table,
            scale: self.scale,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            letters: ground.address(self.letters)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            last: ground.address(self.last)?,
            wide: ground.address(self.wide)?,
            mix_norm: ground.address(self.mix_norm)?,
            mix_down: ground.address(self.mix_down)?,
            mix_up: ground.address(self.mix_up)?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: ground.address(self.gains)?,
            work: ground.address(self.work)?,
            mix_work: ground.address(self.mix_work)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_heads_wide_twelve_one)(&raw, queue) }, of.why)
    }
}

/// Split joined Q8 output, stamp positions and turns before normalization
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptSplit {
    /// 7..=4092
    pub rows: i32,
    /// 0..=4091. offset of the first projected row in this chunk
    pub first: i32,
    pub indexed: bool,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: half [rows][1792], at a multiple of 16
    pub joined: Spot,
    /// written: half [rows][1280], at a multiple of 16
    pub query: Spot,
    /// written: half [rows][512], at a multiple of 16
    pub keys: Spot,
    /// written: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// written: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// written: f32 [rows][64], at a multiple of 16
    pub angles: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptSplit {
    rows: i32,
    first: i32,
    indexed: i32,
    meta: u64,
    joined: u64,
    query: u64,
    keys: u64,
    positions: u64,
    valid: u64,
    angles: u64,
}
const _: () = assert!(size_of::<RawLatentPromptSplit>() == 72 && std::mem::offset_of!(RawLatentPromptSplit, angles) == 64);

impl LatentPromptSplit {
    pub const NAME: &'static str = "attention_latent_prompt_split";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `joined` has; none if the numbers make no size.
    pub fn joined_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1792)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("first", &[self.first], 0..=4091)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.joined.takes("joined", Self::joined_bytes(self.rows), 16)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.rows), 16)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "joined", self.joined.first(Self::joined_bytes(self.rows))),
            (Use::Out, "query", self.query.first(Self::query_bytes(self.rows))),
            (Use::Out, "keys", self.keys.first(Self::keys_bytes(self.rows))),
            (Use::Out, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::Out, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::Out, "angles", self.angles.first(Self::angles_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptSplit> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptSplit {
            rows: self.rows,
            first: self.first,
            indexed: i32::from(self.indexed),
            meta: ground.address(self.meta)?,
            joined: ground.address(self.joined)?,
            query: ground.address(self.query)?,
            keys: ground.address(self.keys)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_split)(&raw, queue) }, of.why)
    }
}

/// Turn queries, score, sink softmax, inverse turn and round by 128
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptRead {
    /// 7..=4092
    pub rows: i32,
    /// 1..=4092. compact suffix, scored against the complete window
    pub keep: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// read: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// read: f32 [rows][64], at a multiple of 16
    pub angles: Spot,
    /// read: half [256][512], at a multiple of 16; may be missing. absent: no row sees one before the chunk
    pub ring: Option<Spot>,
    /// read: half [rows][512], at a multiple of 16
    pub window: Spot,
    /// read: i32 [rows][512], at a multiple of 4; may be missing
    pub chosen: Option<Spot>,
    /// read: u8 [groups][356], at a multiple of 4; may be missing
    pub cache: Option<Spot>,
    /// read: half [keep][16][512], at a multiple of 16
    pub query: Spot,
    /// read: f32 [16], at a multiple of 4
    pub sink: Spot,
    /// written: f32 [keep][16][640], at a multiple of 16
    pub scores: Spot,
    /// written: half [keep][16][512], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptRead {
    rows: i32,
    keep: i32,
    groups: i32,
    ratio: i32,
    positions: u64,
    valid: u64,
    angles: u64,
    ring: u64,
    window: u64,
    chosen: u64,
    cache: u64,
    query: u64,
    sink: u64,
    scores: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentPromptRead>() == 104 && std::mem::offset_of!(RawLatentPromptRead, output) == 96);

impl LatentPromptRead {
    pub const NAME: &'static str = "attention_latent_prompt_read";

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `ring` has; none if the numbers make no size.
    pub fn ring_bytes() -> Option<u64> {
        bytes(16, &[whole(256), whole(512)])
    }

    /// So many bytes `window` has; none if the numbers make no size.
    pub fn window_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(512)])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(16), whole(512)])
    }

    /// So many bytes `sink` has; none if the numbers make no size.
    pub fn sink_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(keep: i32) -> Option<u64> {
        bytes(32, &[whole(keep), whole(16), whole(640)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(16), whole(512)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("keep", &[self.keep], 1..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 16)?;
        self.ring.map_or(Ok(()), |spot| spot.takes("ring", Self::ring_bytes(), 16))?;
        self.window.takes("window", Self::window_bytes(self.rows), 16)?;
        self.chosen.map_or(Ok(()), |spot| spot.takes("chosen", Self::chosen_bytes(self.rows), 4))?;
        self.cache.map_or(Ok(()), |spot| spot.takes("cache", Self::cache_bytes(self.groups), 4))?;
        self.query.takes("query", Self::query_bytes(self.keep), 16)?;
        self.sink.takes("sink", Self::sink_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.keep), 16)?;
        self.output.takes("output", Self::output_bytes(self.keep), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "positions", self.positions.first(Self::positions_bytes(self.rows)))),
            Some((Use::In, "valid", self.valid.first(Self::valid_bytes(self.rows)))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            self.ring.map(|spot| (Use::In, "ring", spot.first(Self::ring_bytes()))),
            Some((Use::In, "window", self.window.first(Self::window_bytes(self.rows)))),
            self.chosen.map(|spot| (Use::In, "chosen", spot.first(Self::chosen_bytes(self.rows)))),
            self.cache.map(|spot| (Use::In, "cache", spot.first(Self::cache_bytes(self.groups)))),
            Some((Use::In, "query", self.query.first(Self::query_bytes(self.keep)))),
            Some((Use::In, "sink", self.sink.first(Self::sink_bytes()))),
            Some((Use::Out, "scores", self.scores.first(Self::scores_bytes(self.keep)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.keep)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptRead {
            rows: self.rows,
            keep: self.keep,
            groups: self.groups,
            ratio: self.ratio,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
            ring: self.ring.map_or(Ok(0), |spot| ground.address(spot))?,
            window: ground.address(self.window)?,
            chosen: self.chosen.map_or(Ok(0), |spot| ground.address(spot))?,
            cache: self.cache.map_or(Ok(0), |spot| ground.address(spot))?,
            query: ground.address(self.query)?,
            sink: ground.address(self.sink)?,
            scores: ground.address(self.scores)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_read)(&raw, queue) }, of.why)
    }
}

/// Gather visible attention keys for the two matrix products
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptHot {
    /// 7..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: u8 [groups][356], at a multiple of 4
    pub cache: Spot,
    /// written: u8 [groups][288], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptHot {
    rows: i32,
    groups: i32,
    ratio: i32,
    meta: u64,
    cache: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentPromptHot>() == 40 && std::mem::offset_of!(RawLatentPromptHot, output) == 32);

impl LatentPromptHot {
    pub const NAME: &'static str = "attention_latent_prompt_hot";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(288)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 4)?;
        self.output.takes("output", Self::output_bytes(self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptHot> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptHot {
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            meta: ground.address(self.meta)?,
            cache: ground.address(self.cache)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_hot)(&raw, queue) }, of.why)
    }
}

/// Stage the live prefix of the 68-byte index in dense rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptKeys {
    /// 7..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: u8 [groups][356], at a multiple of 4
    pub cache: Spot,
    /// written: u8 [groups][68], at a multiple of 4
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptKeys {
    rows: i32,
    groups: i32,
    ratio: i32,
    meta: u64,
    cache: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentPromptKeys>() == 40 && std::mem::offset_of!(RawLatentPromptKeys, output) == 32);

impl LatentPromptKeys {
    pub const NAME: &'static str = "attention_latent_prompt_keys";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(68)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 4)?;
        self.output.takes("output", Self::output_bytes(self.groups), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptKeys> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptKeys {
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            meta: ground.address(self.meta)?,
            cache: ground.address(self.cache)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_keys)(&raw, queue) }, of.why)
    }
}

/// Score the live compact cache into four owners' score rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptPlace {
    /// 7..=4092
    pub rows: i32,
    /// 1..=1048576
    pub groups: i32,
    /// 0..=3
    pub rank: i32,
    /// 1..=2
    pub ratio: i32,
    /// 0..=4091
    pub first: i32,
    /// 1..=4092
    pub count: i32,
    /// 8..=1024
    pub part: i32,
    pub orders: [u32; 12],
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: u8 [4][rows][560], at a multiple of 16
    pub asked: Spot,
    /// read: u8 [groups][68], at a multiple of 4
    pub keys: Spot,
    /// read and written: half [part][up(groups, 64)], at a multiple of 16
    pub table0: Spot,
    /// read and written: half [part][up(groups, 64)], at a multiple of 16
    pub table1: Spot,
    /// read and written: half [part][up(groups, 64)], at a multiple of 16
    pub table2: Spot,
    /// read and written: half [part][up(groups, 64)], at a multiple of 16
    pub table3: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptPlace {
    rows: i32,
    groups: i32,
    rank: i32,
    ratio: i32,
    first: i32,
    count: i32,
    part: i32,
    orders: [u32; 12],
    meta: u64,
    asked: u64,
    keys: u64,
    table0: u64,
    table1: u64,
    table2: u64,
    table3: u64,
}
const _: () = assert!(size_of::<RawLatentPromptPlace>() == 136 && std::mem::offset_of!(RawLatentPromptPlace, table3) == 128);

impl LatentPromptPlace {
    pub const NAME: &'static str = "attention_latent_prompt_place";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `asked` has; none if the numbers make no size.
    pub fn asked_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(4), whole(rows), whole(560)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(68)])
    }

    /// So many bytes `table0` has; none if the numbers make no size.
    pub fn table0_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `table1` has; none if the numbers make no size.
    pub fn table1_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `table2` has; none if the numbers make no size.
    pub fn table2_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `table3` has; none if the numbers make no size.
    pub fn table3_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(part), up(whole(groups), whole(64))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("groups", &[self.groups], 1..=1048576)?;
        range("rank", &[self.rank], 0..=3)?;
        range("ratio", &[self.ratio], 1..=2)?;
        range("first", &[self.first], 0..=4091)?;
        range("count", &[self.count], 1..=4092)?;
        range("part", &[self.part], 8..=1024)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.asked.takes("asked", Self::asked_bytes(self.rows), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.groups), 4)?;
        self.table0.takes("table0", Self::table0_bytes(self.part, self.groups), 16)?;
        self.table1.takes("table1", Self::table1_bytes(self.part, self.groups), 16)?;
        self.table2.takes("table2", Self::table2_bytes(self.part, self.groups), 16)?;
        self.table3.takes("table3", Self::table3_bytes(self.part, self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "asked", self.asked.first(Self::asked_bytes(self.rows))),
            (Use::In, "keys", self.keys.first(Self::keys_bytes(self.groups))),
            (Use::InOut, "table0", self.table0.first(Self::table0_bytes(self.part, self.groups))),
            (Use::InOut, "table1", self.table1.first(Self::table1_bytes(self.part, self.groups))),
            (Use::InOut, "table2", self.table2.first(Self::table2_bytes(self.part, self.groups))),
            (Use::InOut, "table3", self.table3.first(Self::table3_bytes(self.part, self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptPlace> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptPlace {
            rows: self.rows,
            groups: self.groups,
            rank: self.rank,
            ratio: self.ratio,
            first: self.first,
            count: self.count,
            part: self.part,
            orders: self.orders,
            meta: ground.address(self.meta)?,
            asked: ground.address(self.asked)?,
            keys: ground.address(self.keys)?,
            table0: ground.address(self.table0)?,
            table1: ground.address(self.table1)?,
            table2: ground.address(self.table2)?,
            table3: ground.address(self.table3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_place)(&raw, queue) }, of.why)
    }
}

/// Broadcast a disjoint range of questions, choices, blocks or Engram quarters to all ranks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptSpread {
    /// 16..=52377600
    pub length: i32,
    /// read: u8 [length], at a multiple of 16
    pub input: Spot,
    /// read and written: u8 [length], at a multiple of 16
    pub dst0: Spot,
    /// read and written: u8 [length], at a multiple of 16
    pub dst1: Spot,
    /// read and written: u8 [length], at a multiple of 16
    pub dst2: Spot,
    /// read and written: u8 [length], at a multiple of 16
    pub dst3: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptSpread {
    length: i32,
    input: u64,
    dst0: u64,
    dst1: u64,
    dst2: u64,
    dst3: u64,
}
const _: () = assert!(size_of::<RawLatentPromptSpread>() == 48 && std::mem::offset_of!(RawLatentPromptSpread, dst3) == 40);

impl LatentPromptSpread {
    pub const NAME: &'static str = "attention_latent_prompt_spread";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(length: i32) -> Option<u64> {
        bytes(8, &[whole(length)])
    }

    /// So many bytes `dst0` has; none if the numbers make no size.
    pub fn dst0_bytes(length: i32) -> Option<u64> {
        bytes(8, &[whole(length)])
    }

    /// So many bytes `dst1` has; none if the numbers make no size.
    pub fn dst1_bytes(length: i32) -> Option<u64> {
        bytes(8, &[whole(length)])
    }

    /// So many bytes `dst2` has; none if the numbers make no size.
    pub fn dst2_bytes(length: i32) -> Option<u64> {
        bytes(8, &[whole(length)])
    }

    /// So many bytes `dst3` has; none if the numbers make no size.
    pub fn dst3_bytes(length: i32) -> Option<u64> {
        bytes(8, &[whole(length)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("length", &[self.length], 16..=52377600)?;
        self.input.takes("input", Self::input_bytes(self.length), 16)?;
        self.dst0.takes("dst0", Self::dst0_bytes(self.length), 16)?;
        self.dst1.takes("dst1", Self::dst1_bytes(self.length), 16)?;
        self.dst2.takes("dst2", Self::dst2_bytes(self.length), 16)?;
        self.dst3.takes("dst3", Self::dst3_bytes(self.length), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.length))),
            (Use::InOut, "dst0", self.dst0.first(Self::dst0_bytes(self.length))),
            (Use::InOut, "dst1", self.dst1.first(Self::dst1_bytes(self.length))),
            (Use::InOut, "dst2", self.dst2.first(Self::dst2_bytes(self.length))),
            (Use::InOut, "dst3", self.dst3.first(Self::dst3_bytes(self.length))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptSpread> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptSpread {
            length: self.length,
            input: ground.address(self.input)?,
            dst0: ground.address(self.dst0)?,
            dst1: ground.address(self.dst1)?,
            dst2: ground.address(self.dst2)?,
            dst3: ground.address(self.dst3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_spread)(&raw, queue) }, of.why)
    }
}

/// Send each quarter of an Engram projection only to the rank applying its gate
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptScatter {
    /// 8..=4092
    pub rows: i32,
    /// read: half [rows][6400], at a multiple of 16
    pub input: Spot,
    /// read and written: half [up(rows, 4) / 4][6400], at a multiple of 16
    pub dst0: Spot,
    /// read and written: half [up(rows, 4) / 4][6400], at a multiple of 16
    pub dst1: Spot,
    /// read and written: half [up(rows, 4) / 4][6400], at a multiple of 16
    pub dst2: Spot,
    /// read and written: half [up(rows, 4) / 4][6400], at a multiple of 16
    pub dst3: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptScatter {
    rows: i32,
    input: u64,
    dst0: u64,
    dst1: u64,
    dst2: u64,
    dst3: u64,
}
const _: () = assert!(size_of::<RawLatentPromptScatter>() == 48 && std::mem::offset_of!(RawLatentPromptScatter, dst3) == 40);

impl LatentPromptScatter {
    pub const NAME: &'static str = "attention_latent_prompt_scatter";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6400)])
    }

    /// So many bytes `dst0` has; none if the numbers make no size.
    pub fn dst0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(6400)])
    }

    /// So many bytes `dst1` has; none if the numbers make no size.
    pub fn dst1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(6400)])
    }

    /// So many bytes `dst2` has; none if the numbers make no size.
    pub fn dst2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(6400)])
    }

    /// So many bytes `dst3` has; none if the numbers make no size.
    pub fn dst3_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(6400)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 8..=4092)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.dst0.takes("dst0", Self::dst0_bytes(self.rows), 16)?;
        self.dst1.takes("dst1", Self::dst1_bytes(self.rows), 16)?;
        self.dst2.takes("dst2", Self::dst2_bytes(self.rows), 16)?;
        self.dst3.takes("dst3", Self::dst3_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::InOut, "dst0", self.dst0.first(Self::dst0_bytes(self.rows))),
            (Use::InOut, "dst1", self.dst1.first(Self::dst1_bytes(self.rows))),
            (Use::InOut, "dst2", self.dst2.first(Self::dst2_bytes(self.rows))),
            (Use::InOut, "dst3", self.dst3.first(Self::dst3_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptScatter> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptScatter {
            rows: self.rows,
            input: ground.address(self.input)?,
            dst0: ground.address(self.dst0)?,
            dst1: ground.address(self.dst1)?,
            dst2: ground.address(self.dst2)?,
            dst3: ground.address(self.dst3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_scatter)(&raw, queue) }, of.why)
    }
}

/// Advance the links epoch before using a peer's data or releasing a score slice
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptMeet {
    /// 0..=3
    pub rank: i32,
    /// 7..=4092
    pub rows: i32,
    /// 0..=39
    pub layer: i32,
    /// 0..=65535
    pub phase: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read and written: u8 [256], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256], at a multiple of 16
    pub box2: Spot,
    /// read and written: u8 [256], at a multiple of 16
    pub box3: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptMeet {
    rank: i32,
    rows: i32,
    layer: i32,
    phase: i32,
    meta: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
}
const _: () = assert!(size_of::<RawLatentPromptMeet>() == 56 && std::mem::offset_of!(RawLatentPromptMeet, box3) == 48);

impl LatentPromptMeet {
    pub const NAME: &'static str = "attention_latent_prompt_meet";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 7..=4092)?;
        range("layer", &[self.layer], 0..=39)?;
        range("phase", &[self.phase], 0..=65535)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.box0.takes("box0", Self::box0_bytes(), 16)?;
        self.box1.takes("box1", Self::box1_bytes(), 16)?;
        self.box2.takes("box2", Self::box2_bytes(), 16)?;
        self.box3.takes("box3", Self::box3_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes())),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes())),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes())),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptMeet> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptMeet {
            rank: self.rank,
            rows: self.rows,
            layer: self.layer,
            phase: self.phase,
            meta: ground.address(self.meta)?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_meet)(&raw, queue) }, of.why)
    }
}

/// Prompt activations times contiguous restored planes, one ordered FP32 sum
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptProduct {
    /// 7..=4092
    pub rows: i32,
    /// 32..=6144. multiple of 32
    pub inner: i32,
    /// 32..=8192. multiple of 32
    pub columns: i32,
    /// 1..=2
    pub groups: i32,
    /// read: half [rows][groups][inner], at a multiple of 16
    pub input: Spot,
    /// read: half [inner][groups][columns], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][groups][columns], at a multiple of 4
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptProduct {
    rows: i32,
    inner: i32,
    columns: i32,
    groups: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentPromptProduct>() == 40 && std::mem::offset_of!(RawLatentPromptProduct, output) == 32);

impl LatentPromptProduct {
    pub const NAME: &'static str = "attention_latent_prompt_product";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, groups: i32, inner: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(groups), whole(inner)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(inner: i32, groups: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(inner), whole(groups), whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, groups: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(groups), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("inner", &[self.inner], 32..=6144)?;
        range("columns", &[self.columns], 32..=8192)?;
        range("groups", &[self.groups], 1..=2)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.groups, self.inner), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.inner, self.groups, self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.groups, self.columns), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.groups, self.inner))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.inner, self.groups, self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.groups, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptProduct> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptProduct {
            rows: self.rows,
            inner: self.inner,
            columns: self.columns,
            groups: self.groups,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_product)(&raw, queue) }, of.why)
    }
}

/// Project OB straight into the receivers' slots and keep the local quarter
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptOutput {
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
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: half [2048][5120], at a multiple of 16
    pub matrix: Spot,
    /// written: half [up(rows, 4) / 4][5120], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptOutput {
    rows: i32,
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentPromptOutput>() == 72 && std::mem::offset_of!(RawLatentPromptOutput, output) == 64);

impl LatentPromptOutput {
    pub const NAME: &'static str = "attention_latent_prompt_output";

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

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(5120)])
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
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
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
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptOutput> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptOutput {
            rows: self.rows,
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_output)(&raw, queue) }, of.why)
    }
}

/// Shared expert output in 576-wide rows with one FP32 sum
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptDown {
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][576], at a multiple of 16
    pub input: Spot,
    /// read: half [5120][576], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][5120], at a multiple of 4
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptDown {
    rows: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentPromptDown>() == 32 && std::mem::offset_of!(RawLatentPromptDown, output) == 24);

impl LatentPromptDown {
    pub const NAME: &'static str = "attention_latent_prompt_down";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(576)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(5120), whole(576)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 4)?;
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptDown> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptDown {
            rows: self.rows,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_down)(&raw, queue) }, of.why)
    }
}

/// Expand the live MX4 keys once for eight-head partials
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptExpand {
    /// 7..=4092
    pub rows: i32,
    /// 1..=524288
    pub groups: i32,
    /// 1..=2
    pub ratio: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: u8 [groups][356], at a multiple of 4
    pub cache: Spot,
    /// written: half [groups][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptExpand {
    rows: i32,
    groups: i32,
    ratio: i32,
    meta: u64,
    cache: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLatentPromptExpand>() == 40 && std::mem::offset_of!(RawLatentPromptExpand, output) == 32);

impl LatentPromptExpand {
    pub const NAME: &'static str = "attention_latent_prompt_expand";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `cache` has; none if the numbers make no size.
    pub fn cache_bytes(groups: i32) -> Option<u64> {
        bytes(8, &[whole(groups), whole(356)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(groups), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("groups", &[self.groups], 1..=524288)?;
        range("ratio", &[self.ratio], 1..=2)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.cache.takes("cache", Self::cache_bytes(self.groups), 4)?;
        self.output.takes("output", Self::output_bytes(self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "cache", self.cache.first(Self::cache_bytes(self.groups))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptExpand> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptExpand {
            rows: self.rows,
            groups: self.groups,
            ratio: self.ratio,
            meta: ground.address(self.meta)?,
            cache: ground.address(self.cache)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_expand)(&raw, queue) }, of.why)
    }
}

/// Post all live index partials of a query slice to their owners
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptPush {
    /// 7..=4092
    pub rows: i32,
    /// 1..=524288
    pub groups: i32,
    /// 0..=3
    pub rank: i32,
    /// 1..=2
    pub ratio: i32,
    /// 0..=4091
    pub first: i32,
    /// 1..=1024
    pub count: i32,
    /// 16..=256
    pub part: i32,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: half [rows][8][128], at a multiple of 16
    pub query: Spot,
    /// read: half [rows][8], at a multiple of 16
    pub weights: Spot,
    /// read: half [groups][128], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [4][part][up(groups, 64)], at a multiple of 256
    pub box0: Spot,
    /// read and written: half [4][part][up(groups, 64)], at a multiple of 256
    pub box1: Spot,
    /// read and written: half [4][part][up(groups, 64)], at a multiple of 256
    pub box2: Spot,
    /// read and written: half [4][part][up(groups, 64)], at a multiple of 256
    pub box3: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptPush {
    rows: i32,
    groups: i32,
    rank: i32,
    ratio: i32,
    first: i32,
    count: i32,
    part: i32,
    meta: u64,
    query: u64,
    weights: u64,
    keys: u64,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
}
const _: () = assert!(size_of::<RawLatentPromptPush>() == 96 && std::mem::offset_of!(RawLatentPromptPush, box3) == 88);

impl LatentPromptPush {
    pub const NAME: &'static str = "attention_latent_prompt_push";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(128)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(groups: i32) -> Option<u64> {
        bytes(16, &[whole(groups), whole(128)])
    }

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(part), up(whole(groups), whole(64))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("groups", &[self.groups], 1..=524288)?;
        range("rank", &[self.rank], 0..=3)?;
        range("ratio", &[self.ratio], 1..=2)?;
        range("first", &[self.first], 0..=4091)?;
        range("count", &[self.count], 1..=1024)?;
        range("part", &[self.part], 16..=256)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.groups), 16)?;
        self.box0.takes("box0", Self::box0_bytes(self.part, self.groups), 256)?;
        self.box1.takes("box1", Self::box1_bytes(self.part, self.groups), 256)?;
        self.box2.takes("box2", Self::box2_bytes(self.part, self.groups), 256)?;
        self.box3.takes("box3", Self::box3_bytes(self.part, self.groups), 256)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "query", self.query.first(Self::query_bytes(self.rows))),
            (Use::In, "weights", self.weights.first(Self::weights_bytes(self.rows))),
            (Use::In, "keys", self.keys.first(Self::keys_bytes(self.groups))),
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.part, self.groups))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.part, self.groups))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.part, self.groups))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.part, self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptPush> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptPush {
            rows: self.rows,
            groups: self.groups,
            rank: self.rank,
            ratio: self.ratio,
            first: self.first,
            count: self.count,
            part: self.part,
            meta: ground.address(self.meta)?,
            query: ground.address(self.query)?,
            weights: ground.address(self.weights)?,
            keys: ground.address(self.keys)?,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_push)(&raw, queue) }, of.why)
    }
}

/// Reduce this rank's posted scores in the short or long order of each 32-row tile
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptTake {
    /// 7..=4092
    pub rows: i32,
    /// 1..=524288
    pub groups: i32,
    /// 0..=3
    pub rank: i32,
    /// 1..=2
    pub ratio: i32,
    /// 1..=1024
    pub count: i32,
    /// 16..=256
    pub part: i32,
    pub orders: [u32; 12],
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// read: half [4][part][up(groups, 64)], at a multiple of 256
    pub inbox: Spot,
    /// written: half [part][up(groups, 64)], at a multiple of 16
    pub scores: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptTake {
    rows: i32,
    groups: i32,
    rank: i32,
    ratio: i32,
    count: i32,
    part: i32,
    orders: [u32; 12],
    meta: u64,
    inbox: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawLatentPromptTake>() == 96 && std::mem::offset_of!(RawLatentPromptTake, scores) == 88);

impl LatentPromptTake {
    pub const NAME: &'static str = "attention_latent_prompt_take";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `inbox` has; none if the numbers make no size.
    pub fn inbox_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(part), up(whole(groups), whole(64))])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(part: i32, groups: i32) -> Option<u64> {
        bytes(16, &[whole(part), up(whole(groups), whole(64))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        range("groups", &[self.groups], 1..=524288)?;
        range("rank", &[self.rank], 0..=3)?;
        range("ratio", &[self.ratio], 1..=2)?;
        range("count", &[self.count], 1..=1024)?;
        range("part", &[self.part], 16..=256)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.inbox.takes("inbox", Self::inbox_bytes(self.part, self.groups), 256)?;
        self.scores.takes("scores", Self::scores_bytes(self.part, self.groups), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::In, "inbox", self.inbox.first(Self::inbox_bytes(self.part, self.groups))),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes(self.part, self.groups))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptTake> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptTake {
            rows: self.rows,
            groups: self.groups,
            rank: self.rank,
            ratio: self.ratio,
            count: self.count,
            part: self.part,
            orders: self.orders,
            meta: ground.address(self.meta)?,
            inbox: ground.address(self.inbox)?,
            scores: ground.address(self.scores)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_take)(&raw, queue) }, of.why)
    }
}

/// P multiplies the normalized rows and turns the query heads
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptQueries {
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][1280], at a multiple of 16
    pub low: Spot,
    /// read: half [1024][1280], at a multiple of 16
    pub matrix: Spot,
    /// read: f32 [rows][64], at a multiple of 4
    pub angles: Spot,
    /// written: half [rows][8][128], at a multiple of 16
    pub query: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptQueries {
    rows: i32,
    low: u64,
    matrix: u64,
    angles: u64,
    query: u64,
}
const _: () = assert!(size_of::<RawLatentPromptQueries>() == 40 && std::mem::offset_of!(RawLatentPromptQueries, query) == 32);

impl LatentPromptQueries {
    pub const NAME: &'static str = "attention_latent_prompt_queries";

    /// So many bytes `low` has; none if the numbers make no size.
    pub fn low_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1280)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(1280)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// So many bytes `query` has; none if the numbers make no size.
    pub fn query_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.low.takes("low", Self::low_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.query.takes("query", Self::query_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "low", self.low.first(Self::low_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::Out, "query", self.query.first(Self::query_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptQueries> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptQueries {
            rows: self.rows,
            low: ground.address(self.low)?,
            matrix: ground.address(self.matrix)?,
            angles: ground.address(self.angles)?,
            query: ground.address(self.query)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_queries)(&raw, queue) }, of.why)
    }
}

/// X retains the forty chains of the head scale projection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptWeights {
    /// 7..=4092
    pub rows: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// read: half [8][5120], at a multiple of 16
    pub project: Spot,
    /// written: half [rows][8], at a multiple of 16
    pub weights: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptWeights {
    rows: i32,
    hidden: u64,
    project: u64,
    weights: u64,
}
const _: () = assert!(size_of::<RawLatentPromptWeights>() == 32 && std::mem::offset_of!(RawLatentPromptWeights, weights) == 24);

impl LatentPromptWeights {
    pub const NAME: &'static str = "attention_latent_prompt_weights";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `project` has; none if the numbers make no size.
    pub fn project_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(5120)])
    }

    /// So many bytes `weights` has; none if the numbers make no size.
    pub fn weights_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(8)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.project.takes("project", Self::project_bytes(), 16)?;
        self.weights.takes("weights", Self::weights_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::In, "project", self.project.first(Self::project_bytes())),
            (Use::Out, "weights", self.weights.first(Self::weights_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptWeights> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptWeights {
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            project: ground.address(self.project)?,
            weights: ground.address(self.weights)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_weights)(&raw, queue) }, of.why)
    }
}

/// Same absolute positions and turns as the local prompt split
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentPromptClock {
    /// 7..=4092
    pub rows: i32,
    pub indexed: bool,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// written: u64 [rows], at a multiple of 8
    pub positions: Spot,
    /// written: u8 [rows], at a multiple of 16
    pub valid: Spot,
    /// written: f32 [rows][64], at a multiple of 16
    pub angles: Spot,
}

#[repr(C)]
pub(crate) struct RawLatentPromptClock {
    rows: i32,
    indexed: i32,
    meta: u64,
    positions: u64,
    valid: u64,
    angles: u64,
}
const _: () = assert!(size_of::<RawLatentPromptClock>() == 40 && std::mem::offset_of!(RawLatentPromptClock, angles) == 32);

impl LatentPromptClock {
    pub const NAME: &'static str = "attention_latent_prompt_clock";

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `positions` has; none if the numbers make no size.
    pub fn positions_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows)])
    }

    /// So many bytes `valid` has; none if the numbers make no size.
    pub fn valid_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.valid.takes("valid", Self::valid_bytes(self.rows), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::Out, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::Out, "valid", self.valid.first(Self::valid_bytes(self.rows))),
            (Use::Out, "angles", self.angles.first(Self::angles_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLatentPromptClock> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLatentPromptClock {
            rows: self.rows,
            indexed: i32::from(self.indexed),
            meta: ground.address(self.meta)?,
            positions: ground.address(self.positions)?,
            valid: ground.address(self.valid)?,
            angles: ground.address(self.angles)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.latent_prompt_clock)(&raw, queue) }, of.why)
    }
}

/// Score disjoint query rows and share just their chosen key groups
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongIndex {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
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
    /// 512..=4096
    pub rows: i32,
    /// 128..=2048
    pub stripe: i32,
    /// 1..=1
    pub keep: i32,
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// read: i32 [1], at a multiple of 4
    pub first: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub places: Spot,
    /// read: i32 [pages], at a multiple of 4
    pub table: Spot,
    /// read: half [rows][(8192 / cards) + 1152], at a multiple of 16
    pub projected: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: f32 [rows][2][64], at a multiple of 4
    pub angles: Spot,
    /// read: half [3][128], at a multiple of 16
    pub past: Spot,
    /// written: half [keep][3][128], at a multiple of 16
    pub history: Spot,
    /// read and written: half [slots][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [slots / 4][128], at a multiple of 16
    pub index: Spot,
    /// work space: f32 [stripe][slots / 4], at a multiple of 4
    pub scores: Spot,
    /// work space: i32 [rows][512], at a multiple of 16
    pub chosen: Spot,
    /// work space: i32 [rows][512], at a multiple of 16
    pub peer0: Spot,
    /// work space: i32 [rows][512], at a multiple of 16; may be missing
    pub peer1: Option<Spot>,
    /// work space: i32 [rows][512], at a multiple of 16; may be missing
    pub peer2: Option<Spot>,
    /// work space: f32 [rows][4608], at a multiple of 4
    pub sums: Spot,
    /// written: half [rows][16 / cards][256], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLongIndex {
    rank: i32,
    cards: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    stripe: i32,
    keep: i32,
    pages: i32,
    slots: i32,
    first: u64,
    places: u64,
    table: u64,
    projected: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    angles: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    scores: u64,
    chosen: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenLongIndex>() == 240 && std::mem::offset_of!(RawQwenLongIndex, output) == 232);

impl QwenLongIndex {
    pub const NAME: &'static str = "attention_qwen_long_index";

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

    /// So many bytes `first` has; none if the numbers make no size.
    pub fn first_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), plus(over(whole(8192), whole(cards)), whole(1152))])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2), whole(64)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[over(whole(slots), whole(4)), whole(128)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(stripe: i32, slots: i32) -> Option<u64> {
        bytes(32, &[whole(stripe), over(whole(slots), whole(4))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `peer0` has; none if the numbers make no size.
    pub fn peer0_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `peer1` has; none if the numbers make no size.
    pub fn peer1_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `peer2` has; none if the numbers make no size.
    pub fn peer2_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4608)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(16), whole(cards)), whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.map_or(Ok(()), |spot| spot.takes("mail2", Self::mail2_bytes(), 16))?;
        self.mail3.map_or(Ok(()), |spot| spot.takes("mail3", Self::mail3_bytes(), 16))?;
        range("rows", &[self.rows], 512..=4096)?;
        range("stripe", &[self.stripe], 128..=2048)?;
        range("keep", &[self.keep], 1..=1)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        self.first.takes("first", Self::first_bytes(), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots), 16)?;
        self.index.takes("index", Self::index_bytes(self.slots), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.stripe, self.slots), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 16)?;
        self.peer0.takes("peer0", Self::peer0_bytes(self.rows), 16)?;
        self.peer1.map_or(Ok(()), |spot| spot.takes("peer1", Self::peer1_bytes(self.rows), 16))?;
        self.peer2.map_or(Ok(()), |spot| spot.takes("peer2", Self::peer2_bytes(self.rows), 16))?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            self.mail2.map(|spot| (Use::InOut, "mail2", spot.first(Self::mail2_bytes()))),
            self.mail3.map(|spot| (Use::InOut, "mail3", spot.first(Self::mail3_bytes()))),
            Some((Use::In, "first", self.first.first(Self::first_bytes()))),
            Some((Use::In, "places", self.places.first(Self::places_bytes(self.rows)))),
            Some((Use::In, "table", self.table.first(Self::table_bytes(self.pages)))),
            Some((Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards)))),
            Some((Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes()))),
            Some((Use::In, "knorm", self.knorm.first(Self::knorm_bytes()))),
            Some((Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes()))),
            Some((Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes()))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::In, "past", self.past.first(Self::past_bytes()))),
            Some((Use::Out, "history", self.history.first(Self::history_bytes(self.keep)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.slots)))),
            Some((Use::InOut, "index", self.index.first(Self::index_bytes(self.slots)))),
            Some((Use::Work, "scores", self.scores.first(Self::scores_bytes(self.stripe, self.slots)))),
            Some((Use::Work, "chosen", self.chosen.first(Self::chosen_bytes(self.rows)))),
            Some((Use::Work, "peer0", self.peer0.first(Self::peer0_bytes(self.rows)))),
            self.peer1.map(|spot| (Use::Work, "peer1", spot.first(Self::peer1_bytes(self.rows)))),
            self.peer2.map(|spot| (Use::Work, "peer2", spot.first(Self::peer2_bytes(self.rows)))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.cards)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongIndex> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongIndex {
            rank: self.rank,
            cards: self.cards,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: self.mail2.map_or(Ok(0), |spot| ground.address(spot))?,
            mail3: self.mail3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            stripe: self.stripe,
            keep: self.keep,
            pages: self.pages,
            slots: self.slots,
            first: ground.address(self.first)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            projected: ground.address(self.projected)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            angles: ground.address(self.angles)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            scores: ground.address(self.scores)?,
            chosen: ground.address(self.chosen)?,
            peer0: ground.address(self.peer0)?,
            peer1: self.peer1.map_or(Ok(0), |spot| ground.address(spot))?,
            peer2: self.peer2.map_or(Ok(0), |spot| ground.address(spot))?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_index)(&raw, queue) }, of.why)
    }
}

/// The same on four cards, but what the heads make of a row goes to the card that keeps the row's streams, beside what the three others put there
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongInner {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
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
    /// 2048..=4096
    pub rows: i32,
    /// 512..=1024
    pub stripe: i32,
    /// 1..=1
    pub keep: i32,
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// read: i32 [1], at a multiple of 4
    pub first: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub places: Spot,
    /// read: i32 [pages], at a multiple of 4
    pub table: Spot,
    /// read: half [rows][(8192 / cards) + 1152], at a multiple of 16
    pub projected: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: f32 [rows][2][64], at a multiple of 4
    pub angles: Spot,
    /// read: half [3][128], at a multiple of 16
    pub past: Spot,
    /// written: half [keep][3][128], at a multiple of 16
    pub history: Spot,
    /// read and written: half [slots][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [slots / 4][128], at a multiple of 16
    pub index: Spot,
    /// work space: f32 [stripe][slots / 4], at a multiple of 4
    pub scores: Spot,
    /// work space: i32 [rows][512], at a multiple of 16
    pub chosen: Spot,
    /// work space: i32 [rows][512], at a multiple of 16
    pub peer0: Spot,
    /// work space: i32 [rows][512], at a multiple of 16
    pub peer1: Spot,
    /// work space: i32 [rows][512], at a multiple of 16
    pub peer2: Spot,
    /// work space: f32 [rows][4608], at a multiple of 4
    pub sums: Spot,
    /// read and written: half [stripe][4096], at a multiple of 16
    pub inner0: Spot,
    /// read and written: half [stripe][4096], at a multiple of 16
    pub inner1: Spot,
    /// read and written: half [stripe][4096], at a multiple of 16
    pub inner2: Spot,
    /// read and written: half [stripe][4096], at a multiple of 16
    pub inner3: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLongInner {
    rank: i32,
    cards: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    rows: i32,
    stripe: i32,
    keep: i32,
    pages: i32,
    slots: i32,
    first: u64,
    places: u64,
    table: u64,
    projected: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    angles: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    scores: u64,
    chosen: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
    sums: u64,
    inner0: u64,
    inner1: u64,
    inner2: u64,
    inner3: u64,
}
const _: () = assert!(size_of::<RawQwenLongInner>() == 264 && std::mem::offset_of!(RawQwenLongInner, inner3) == 256);

impl QwenLongInner {
    pub const NAME: &'static str = "attention_qwen_long_inner";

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

    /// So many bytes `first` has; none if the numbers make no size.
    pub fn first_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), plus(over(whole(8192), whole(cards)), whole(1152))])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2), whole(64)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[over(whole(slots), whole(4)), whole(128)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(stripe: i32, slots: i32) -> Option<u64> {
        bytes(32, &[whole(stripe), over(whole(slots), whole(4))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `peer0` has; none if the numbers make no size.
    pub fn peer0_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `peer1` has; none if the numbers make no size.
    pub fn peer1_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `peer2` has; none if the numbers make no size.
    pub fn peer2_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4608)])
    }

    /// So many bytes `inner0` has; none if the numbers make no size.
    pub fn inner0_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(stripe), whole(4096)])
    }

    /// So many bytes `inner1` has; none if the numbers make no size.
    pub fn inner1_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(stripe), whole(4096)])
    }

    /// So many bytes `inner2` has; none if the numbers make no size.
    pub fn inner2_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(stripe), whole(4096)])
    }

    /// So many bytes `inner3` has; none if the numbers make no size.
    pub fn inner3_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(stripe), whole(4096)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        range("rows", &[self.rows], 2048..=4096)?;
        range("stripe", &[self.stripe], 512..=1024)?;
        range("keep", &[self.keep], 1..=1)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        self.first.takes("first", Self::first_bytes(), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots), 16)?;
        self.index.takes("index", Self::index_bytes(self.slots), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.stripe, self.slots), 4)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 16)?;
        self.peer0.takes("peer0", Self::peer0_bytes(self.rows), 16)?;
        self.peer1.takes("peer1", Self::peer1_bytes(self.rows), 16)?;
        self.peer2.takes("peer2", Self::peer2_bytes(self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 4)?;
        self.inner0.takes("inner0", Self::inner0_bytes(self.stripe), 16)?;
        self.inner1.takes("inner1", Self::inner1_bytes(self.stripe), 16)?;
        self.inner2.takes("inner2", Self::inner2_bytes(self.stripe), 16)?;
        self.inner3.takes("inner3", Self::inner3_bytes(self.stripe), 16)?;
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
            (Use::In, "first", self.first.first(Self::first_bytes())),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.pages))),
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards))),
            (Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes())),
            (Use::In, "knorm", self.knorm.first(Self::knorm_bytes())),
            (Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes())),
            (Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes())),
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::In, "past", self.past.first(Self::past_bytes())),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots))),
            (Use::InOut, "index", self.index.first(Self::index_bytes(self.slots))),
            (Use::Work, "scores", self.scores.first(Self::scores_bytes(self.stripe, self.slots))),
            (Use::Work, "chosen", self.chosen.first(Self::chosen_bytes(self.rows))),
            (Use::Work, "peer0", self.peer0.first(Self::peer0_bytes(self.rows))),
            (Use::Work, "peer1", self.peer1.first(Self::peer1_bytes(self.rows))),
            (Use::Work, "peer2", self.peer2.first(Self::peer2_bytes(self.rows))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::InOut, "inner0", self.inner0.first(Self::inner0_bytes(self.stripe))),
            (Use::InOut, "inner1", self.inner1.first(Self::inner1_bytes(self.stripe))),
            (Use::InOut, "inner2", self.inner2.first(Self::inner2_bytes(self.stripe))),
            (Use::InOut, "inner3", self.inner3.first(Self::inner3_bytes(self.stripe))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongInner> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongInner {
            rank: self.rank,
            cards: self.cards,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            rows: self.rows,
            stripe: self.stripe,
            keep: self.keep,
            pages: self.pages,
            slots: self.slots,
            first: ground.address(self.first)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            projected: ground.address(self.projected)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            angles: ground.address(self.angles)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            scores: ground.address(self.scores)?,
            chosen: ground.address(self.chosen)?,
            peer0: ground.address(self.peer0)?,
            peer1: ground.address(self.peer1)?,
            peer2: ground.address(self.peer2)?,
            sums: ground.address(self.sums)?,
            inner0: ground.address(self.inner0)?,
            inner1: ground.address(self.inner1)?,
            inner2: ground.address(self.inner2)?,
            inner3: ground.address(self.inner3)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_inner)(&raw, queue) }, of.why)
    }
}

/// Score query rows on one card, share KV across eight rows and eight query heads per KV head
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongIndexOne {
    /// 9..=4096
    pub rows: i32,
    /// 1..=1
    pub keep: i32,
    /// 1..=65536
    pub pages: i32,
    /// 16..=1048576
    pub slots: i32,
    /// read: i32 [1], at a multiple of 4
    pub first: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub places: Spot,
    /// read: i32 [pages], at a multiple of 4
    pub table: Spot,
    /// read: half [rows][9856], at a multiple of 16
    pub projected: Spot,
    /// read: half [256], at a multiple of 16
    pub qnorm: Spot,
    /// read: half [256], at a multiple of 16
    pub knorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iqnorm: Spot,
    /// read: half [128], at a multiple of 16
    pub iknorm: Spot,
    /// read: f32 [rows][2][64], at a multiple of 4
    pub angles: Spot,
    /// read: half [3][128], at a multiple of 16
    pub past: Spot,
    /// written: half [keep][3][128], at a multiple of 16
    pub history: Spot,
    /// read and written: half [slots][2][256], at a multiple of 16
    pub keys: Spot,
    /// read and written: half [slots][2][256], at a multiple of 16
    pub values: Spot,
    /// read and written: half [slots / 4][128], at a multiple of 16
    pub index: Spot,
    /// work space: f32 [rows][slots / 4], at a multiple of 16
    pub scores: Spot,
    /// work space: i32 [rows][512], at a multiple of 16
    pub chosen: Spot,
    /// work space: f32 [(rows * 12864) + ((up(rows, 8) / 8) * 8224)], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][16][256], at a multiple of 16; may be missing
    pub output: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawQwenLongIndexOne {
    rows: i32,
    keep: i32,
    pages: i32,
    slots: i32,
    first: u64,
    places: u64,
    table: u64,
    projected: u64,
    qnorm: u64,
    knorm: u64,
    iqnorm: u64,
    iknorm: u64,
    angles: u64,
    past: u64,
    history: u64,
    keys: u64,
    values: u64,
    index: u64,
    scores: u64,
    chosen: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenLongIndexOne>() == 160 && std::mem::offset_of!(RawQwenLongIndexOne, output) == 152);

impl QwenLongIndexOne {
    pub const NAME: &'static str = "attention_qwen_long_index_one";

    /// So many bytes `first` has; none if the numbers make no size.
    pub fn first_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(9856)])
    }

    /// So many bytes `qnorm` has; none if the numbers make no size.
    pub fn qnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `knorm` has; none if the numbers make no size.
    pub fn knorm_bytes() -> Option<u64> {
        bytes(16, &[whole(256)])
    }

    /// So many bytes `iqnorm` has; none if the numbers make no size.
    pub fn iqnorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `iknorm` has; none if the numbers make no size.
    pub fn iknorm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2), whole(64)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(2), whole(256)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(2), whole(256)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[over(whole(slots), whole(4)), whole(128)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, slots: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(whole(slots), whole(4))])
    }

    /// So many bytes `chosen` has; none if the numbers make no size.
    pub fn chosen_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(512)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(rows), whole(12864)), times(over(up(whole(rows), whole(8)), whole(8)), whole(8224)))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 9..=4096)?;
        range("keep", &[self.keep], 1..=1)?;
        range("pages", &[self.pages], 1..=65536)?;
        range("slots", &[self.slots], 16..=1048576)?;
        self.first.takes("first", Self::first_bytes(), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows), 16)?;
        self.qnorm.takes("qnorm", Self::qnorm_bytes(), 16)?;
        self.knorm.takes("knorm", Self::knorm_bytes(), 16)?;
        self.iqnorm.takes("iqnorm", Self::iqnorm_bytes(), 16)?;
        self.iknorm.takes("iknorm", Self::iknorm_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots), 16)?;
        self.index.takes("index", Self::index_bytes(self.slots), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.slots), 16)?;
        self.chosen.takes("chosen", Self::chosen_bytes(self.rows), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 16)?;
        self.output.map_or(Ok(()), |spot| spot.takes("output", Self::output_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "first", self.first.first(Self::first_bytes()))),
            Some((Use::In, "places", self.places.first(Self::places_bytes(self.rows)))),
            Some((Use::In, "table", self.table.first(Self::table_bytes(self.pages)))),
            Some((Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows)))),
            Some((Use::In, "qnorm", self.qnorm.first(Self::qnorm_bytes()))),
            Some((Use::In, "knorm", self.knorm.first(Self::knorm_bytes()))),
            Some((Use::In, "iqnorm", self.iqnorm.first(Self::iqnorm_bytes()))),
            Some((Use::In, "iknorm", self.iknorm.first(Self::iknorm_bytes()))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows)))),
            Some((Use::In, "past", self.past.first(Self::past_bytes()))),
            Some((Use::Out, "history", self.history.first(Self::history_bytes(self.keep)))),
            Some((Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.slots)))),
            Some((Use::InOut, "index", self.index.first(Self::index_bytes(self.slots)))),
            Some((Use::Work, "scores", self.scores.first(Self::scores_bytes(self.rows, self.slots)))),
            Some((Use::Work, "chosen", self.chosen.first(Self::chosen_bytes(self.rows)))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows)))),
            self.output.map(|spot| (Use::Out, "output", spot.first(Self::output_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongIndexOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongIndexOne {
            rows: self.rows,
            keep: self.keep,
            pages: self.pages,
            slots: self.slots,
            first: ground.address(self.first)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            projected: ground.address(self.projected)?,
            qnorm: ground.address(self.qnorm)?,
            knorm: ground.address(self.knorm)?,
            iqnorm: ground.address(self.iqnorm)?,
            iknorm: ground.address(self.iknorm)?,
            angles: ground.address(self.angles)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            index: ground.address(self.index)?,
            scores: ground.address(self.scores)?,
            chosen: ground.address(self.chosen)?,
            sums: ground.address(self.sums)?,
            output: self.output.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_index_one)(&raw, queue) }, of.why)
    }
}

/// Transpose the relative bank, extend the current tap and retain the Q and R factors
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkTable {
    /// read: f32 [12][128], at a multiple of 4
    pub q_scale: Spot,
    /// read: f32 [12][16], at a multiple of 4
    pub r_scale: Spot,
    /// read: f32 [16][1024], at a multiple of 4
    pub rel_proj: Spot,
    /// read: f32 [4][256], at a multiple of 4
    pub k_taps: Spot,
    /// read: f32 [4][256], at a multiple of 4
    pub v_taps: Spot,
    /// written: u8 [47872], at a multiple of 128
    pub table: Spot,
}

#[repr(C)]
pub(crate) struct RawInkTable {
    q_scale: u64,
    r_scale: u64,
    rel_proj: u64,
    k_taps: u64,
    v_taps: u64,
    table: u64,
}
const _: () = assert!(size_of::<RawInkTable>() == 48 && std::mem::offset_of!(RawInkTable, table) == 40);

impl InkTable {
    pub const NAME: &'static str = "attention_ink_table";

    /// So many bytes `q_scale` has; none if the numbers make no size.
    pub fn q_scale_bytes() -> Option<u64> {
        bytes(32, &[whole(12), whole(128)])
    }

    /// So many bytes `r_scale` has; none if the numbers make no size.
    pub fn r_scale_bytes() -> Option<u64> {
        bytes(32, &[whole(12), whole(16)])
    }

    /// So many bytes `rel_proj` has; none if the numbers make no size.
    pub fn rel_proj_bytes() -> Option<u64> {
        bytes(32, &[whole(16), whole(1024)])
    }

    /// So many bytes `k_taps` has; none if the numbers make no size.
    pub fn k_taps_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(256)])
    }

    /// So many bytes `v_taps` has; none if the numbers make no size.
    pub fn v_taps_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(256)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(8, &[whole(47872)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.q_scale.takes("q_scale", Self::q_scale_bytes(), 4)?;
        self.r_scale.takes("r_scale", Self::r_scale_bytes(), 4)?;
        self.rel_proj.takes("rel_proj", Self::rel_proj_bytes(), 4)?;
        self.k_taps.takes("k_taps", Self::k_taps_bytes(), 4)?;
        self.v_taps.takes("v_taps", Self::v_taps_bytes(), 4)?;
        self.table.takes("table", Self::table_bytes(), 128)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "q_scale", self.q_scale.first(Self::q_scale_bytes())),
            (Use::In, "r_scale", self.r_scale.first(Self::r_scale_bytes())),
            (Use::In, "rel_proj", self.rel_proj.first(Self::rel_proj_bytes())),
            (Use::In, "k_taps", self.k_taps.first(Self::k_taps_bytes())),
            (Use::In, "v_taps", self.v_taps.first(Self::v_taps_bytes())),
            (Use::Out, "table", self.table.first(Self::table_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkTable> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkTable {
            q_scale: ground.address(self.q_scale)?,
            r_scale: ground.address(self.r_scale)?,
            rel_proj: ground.address(self.rel_proj)?,
            k_taps: ground.address(self.k_taps)?,
            v_taps: ground.address(self.v_taps)?,
            table: ground.address(self.table)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_table)(&raw, queue) }, of.why)
    }
}

/// Inkling round attention with a 1088-place ring of half keys and values
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkLocal {
    /// 1..=8
    pub slots: i32,
    /// 0..=34359738368
    pub kv_step: u64,
    /// 0..=34359738368
    pub history_step: u64,
    /// 1..=5500000000
    pub limit: u64,
    /// read and written: i32 [16], at a multiple of 16
    pub head: Spot,
    /// read: half [8][3872], at a multiple of 16
    pub wide: Spot,
    /// read and written: u8 [((slots - 1) * kv_step) + 1114112], at a multiple of 16
    pub kv: Spot,
    /// read and written: u8 [((slots - 1) * history_step) + 32768], at a multiple of 16
    pub history: Spot,
    /// read: u8 [47872], at a multiple of 128
    pub table: Spot,
    /// written: half [8][1536], at a multiple of 16
    pub gated: Spot,
    /// read and written: u8 [1228800], at a multiple of 128
    pub room: Spot,
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawInkLocal {
    slots: i32,
    kv_step: u64,
    history_step: u64,
    limit: u64,
    head: u64,
    wide: u64,
    kv: u64,
    history: u64,
    table: u64,
    gated: u64,
    room: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawInkLocal>() == 96 && std::mem::offset_of!(RawInkLocal, status) == 88);

impl InkLocal {
    pub const NAME: &'static str = "attention_ink_local";

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(3872)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes(slots: i32, kv_step: u64) -> Option<u64> {
        bytes(8, &[plus(times(less(whole(slots), whole(1)), whole(kv_step)), whole(1114112))])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32, history_step: u64) -> Option<u64> {
        bytes(8, &[plus(times(less(whole(slots), whole(1)), whole(history_step)), whole(32768))])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(8, &[whole(47872)])
    }

    /// So many bytes `gated` has; none if the numbers make no size.
    pub fn gated_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1536)])
    }

    /// So many bytes `room` has; none if the numbers make no size.
    pub fn room_bytes() -> Option<u64> {
        bytes(8, &[whole(1228800)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("slots", &[self.slots], 1..=8)?;
        range("kv_step", &[self.kv_step], 0..=34359738368)?;
        range("history_step", &[self.history_step], 0..=34359738368)?;
        range("limit", &[self.limit], 1..=5500000000)?;
        self.head.takes("head", Self::head_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(), 16)?;
        self.kv.takes("kv", Self::kv_bytes(self.slots, self.kv_step), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots, self.history_step), 16)?;
        self.table.takes("table", Self::table_bytes(), 128)?;
        self.gated.takes("gated", Self::gated_bytes(), 16)?;
        self.room.takes("room", Self::room_bytes(), 128)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "head", self.head.first(Self::head_bytes())),
            (Use::In, "wide", self.wide.first(Self::wide_bytes())),
            (Use::InOut, "kv", self.kv.first(Self::kv_bytes(self.slots, self.kv_step))),
            (Use::InOut, "history", self.history.first(Self::history_bytes(self.slots, self.history_step))),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::Out, "gated", self.gated.first(Self::gated_bytes())),
            (Use::InOut, "room", self.room.first(Self::room_bytes())),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkLocal> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkLocal {
            slots: self.slots,
            kv_step: self.kv_step,
            history_step: self.history_step,
            limit: self.limit,
            head: ground.address(self.head)?,
            wide: ground.address(self.wide)?,
            kv: ground.address(self.kv)?,
            history: ground.address(self.history)?,
            table: ground.address(self.table)?,
            gated: ground.address(self.gated)?,
            room: ground.address(self.room)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_local)(&raw, queue) }, of.why)
    }
}

/// Inkling round attention with a full prefix of eight-bit keys and values
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkGlobal {
    /// 1..=8
    pub slots: i32,
    /// 1..=342
    pub pages: i32,
    /// 0..=34359738368
    pub kv_step: u64,
    /// 0..=34359738368
    pub history_step: u64,
    /// 1..=5500000000
    pub limit: u64,
    /// read and written: i32 [16], at a multiple of 16
    pub head: Spot,
    /// read: half [8][3872], at a multiple of 16
    pub wide: Spot,
    /// read and written: u8 [((slots - 1) * kv_step) + (pages * 2359296)], at a multiple of 16
    pub kv: Spot,
    /// read and written: u8 [((slots - 1) * history_step) + 32768], at a multiple of 16
    pub history: Spot,
    /// read: u8 [47872], at a multiple of 128
    pub table: Spot,
    /// written: half [8][1536], at a multiple of 16
    pub gated: Spot,
    /// read and written: u8 [1228800], at a multiple of 128
    pub room: Spot,
    /// read and written: u32 [1], at a multiple of 4
    pub status: Spot,
}

#[repr(C)]
pub(crate) struct RawInkGlobal {
    slots: i32,
    pages: i32,
    kv_step: u64,
    history_step: u64,
    limit: u64,
    head: u64,
    wide: u64,
    kv: u64,
    history: u64,
    table: u64,
    gated: u64,
    room: u64,
    status: u64,
}
const _: () = assert!(size_of::<RawInkGlobal>() == 96 && std::mem::offset_of!(RawInkGlobal, status) == 88);

impl InkGlobal {
    pub const NAME: &'static str = "attention_ink_global";

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(3872)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes(slots: i32, kv_step: u64, pages: i32) -> Option<u64> {
        bytes(8, &[plus(times(less(whole(slots), whole(1)), whole(kv_step)), times(whole(pages), whole(2359296)))])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32, history_step: u64) -> Option<u64> {
        bytes(8, &[plus(times(less(whole(slots), whole(1)), whole(history_step)), whole(32768))])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(8, &[whole(47872)])
    }

    /// So many bytes `gated` has; none if the numbers make no size.
    pub fn gated_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(1536)])
    }

    /// So many bytes `room` has; none if the numbers make no size.
    pub fn room_bytes() -> Option<u64> {
        bytes(8, &[whole(1228800)])
    }

    /// So many bytes `status` has; none if the numbers make no size.
    pub fn status_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("slots", &[self.slots], 1..=8)?;
        range("pages", &[self.pages], 1..=342)?;
        range("kv_step", &[self.kv_step], 0..=34359738368)?;
        range("history_step", &[self.history_step], 0..=34359738368)?;
        range("limit", &[self.limit], 1..=5500000000)?;
        self.head.takes("head", Self::head_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(), 16)?;
        self.kv.takes("kv", Self::kv_bytes(self.slots, self.kv_step, self.pages), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots, self.history_step), 16)?;
        self.table.takes("table", Self::table_bytes(), 128)?;
        self.gated.takes("gated", Self::gated_bytes(), 16)?;
        self.room.takes("room", Self::room_bytes(), 128)?;
        self.status.takes("status", Self::status_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "head", self.head.first(Self::head_bytes())),
            (Use::In, "wide", self.wide.first(Self::wide_bytes())),
            (Use::InOut, "kv", self.kv.first(Self::kv_bytes(self.slots, self.kv_step, self.pages))),
            (Use::InOut, "history", self.history.first(Self::history_bytes(self.slots, self.history_step))),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::Out, "gated", self.gated.first(Self::gated_bytes())),
            (Use::InOut, "room", self.room.first(Self::room_bytes())),
            (Use::InOut, "status", self.status.first(Self::status_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkGlobal> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkGlobal {
            slots: self.slots,
            pages: self.pages,
            kv_step: self.kv_step,
            history_step: self.history_step,
            limit: self.limit,
            head: ground.address(self.head)?,
            wide: ground.address(self.wide)?,
            kv: ground.address(self.kv)?,
            history: ground.address(self.history)?,
            table: ground.address(self.table)?,
            gated: ground.address(self.gated)?,
            room: ground.address(self.room)?,
            status: ground.address(self.status)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_global)(&raw, queue) }, of.why)
    }
}

/// Muse round_all with full attention in Ink slabs of eight places
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundEight {
    /// 1..=8
    pub rows: i32,
    /// 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two
    pub heads: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848. rows that keys and values have room for
    pub slots: i32,
    /// 1..=8388608. entries of the page table
    pub pages: i32,
    pub eps: f32,
    /// of the scores, before the softmax
    pub scale: f32,
    /// read: i32 [1], at a multiple of 4. rows of the chat, those of this round among them
    pub length: Spot,
    /// read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept
    pub places: Spot,
    /// read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values
    pub table: Spot,
    /// read: i32 [rows], at a multiple of 4. as in round_window
    pub family: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [rows][heads][128], at a multiple of 16. normed where it lies
    pub q: Spot,
    /// read and written: u8 [slots][kv_heads][144], at a multiple of 16
    pub keys: Spot,
    /// read and written: u8 [slots][kv_heads][144], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [rows][85760], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawRoundEight {
    rows: i32,
    heads: i32,
    kv_heads: i32,
    slots: i32,
    pages: i32,
    eps: f32,
    scale: f32,
    length: u64,
    places: u64,
    table: u64,
    family: u64,
    gate: u64,
    k: u64,
    v: u64,
    q: u64,
    keys: u64,
    values: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawRoundEight>() == 128 && std::mem::offset_of!(RawRoundEight, output) == 120);

impl RoundEight {
    pub const NAME: &'static str = "attention_round_eight";

    /// So many bytes `length` has; none if the numbers make no size.
    pub fn length_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `family` has; none if the numbers make no size.
    pub fn family_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(kv_heads), whole(144)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(kv_heads), whole(144)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(85760)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("heads", &[self.heads], 8..=32)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        self.length.takes("length", Self::length_bytes(), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.family.takes("family", Self::family_bytes(self.rows), 4)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_heads), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_heads), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "length", self.length.first(Self::length_bytes())),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.pages))),
            (Use::In, "family", self.family.first(Self::family_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads))),
            (Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.kv_heads))),
            (Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.kv_heads))),
            (Use::InOut, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRoundEight> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRoundEight {
            rows: self.rows,
            heads: self.heads,
            kv_heads: self.kv_heads,
            slots: self.slots,
            pages: self.pages,
            eps: self.eps,
            scale: self.scale,
            length: ground.address(self.length)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            family: ground.address(self.family)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            q: ground.address(self.q)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.round_eight)(&raw, queue) }, of.why)
    }
}

/// Muse rounds_all with full attention in Ink slabs of eight places
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundsEight {
    /// 1..=64. of all chats together
    pub rows: i32,
    /// 1..=64. entries: a chat with 1 to 8 of its rows, or with none
    pub chats: i32,
    /// 1..=256. lines of the page tables
    pub tables: i32,
    /// 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two
    pub heads: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=8388608. entries of each chat's page table
    pub pages: i32,
    pub eps: f32,
    pub scale: f32,
    /// read: i32 [chats + 1], at a multiple of 4. a chat's first row in this round, no more than 8 before the next chat's; the last number is `rows`
    pub starts: Spot,
    /// read: i32 [chats], at a multiple of 4. rows of each entry's chat up to its last row here
    pub length: Spot,
    /// read: i32 [chats], at a multiple of 4. each entry's line in `table`
    pub whose: Spot,
    /// read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept
    pub places: Spot,
    /// read: i32 [tables][pages], at a multiple of 4. page of the chat -> page of keys and values
    pub table: Spot,
    /// read: i32 [rows], at a multiple of 4. as in round_window; bit 0 is the chat's first row
    pub family: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub v: Spot,
    /// read and written: half [rows][heads][128], at a multiple of 16
    pub q: Spot,
    /// read and written: u8 [slots][kv_heads][144], at a multiple of 16
    pub keys: Spot,
    /// read and written: u8 [slots][kv_heads][144], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [rows][85760], at a multiple of 16
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawRoundsEight {
    rows: i32,
    chats: i32,
    tables: i32,
    heads: i32,
    kv_heads: i32,
    slots: i32,
    pages: i32,
    eps: f32,
    scale: f32,
    starts: u64,
    length: u64,
    whose: u64,
    places: u64,
    table: u64,
    family: u64,
    gate: u64,
    k: u64,
    v: u64,
    q: u64,
    keys: u64,
    values: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawRoundsEight>() == 152 && std::mem::offset_of!(RawRoundsEight, output) == 144);

impl RoundsEight {
    pub const NAME: &'static str = "attention_rounds_eight";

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

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(kv_heads), whole(144)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(kv_heads), whole(144)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(85760)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("chats", &[self.chats], 1..=64)?;
        range("tables", &[self.tables], 1..=256)?;
        range("heads", &[self.heads], 8..=32)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        self.starts.takes("starts", Self::starts_bytes(self.chats), 4)?;
        self.length.takes("length", Self::length_bytes(self.chats), 4)?;
        self.whose.takes("whose", Self::whose_bytes(self.chats), 4)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.tables, self.pages), 4)?;
        self.family.takes("family", Self::family_bytes(self.rows), 4)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_heads), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_heads), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "starts", self.starts.first(Self::starts_bytes(self.chats))),
            (Use::In, "length", self.length.first(Self::length_bytes(self.chats))),
            (Use::In, "whose", self.whose.first(Self::whose_bytes(self.chats))),
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.tables, self.pages))),
            (Use::In, "family", self.family.first(Self::family_bytes(self.rows))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads))),
            (Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.kv_heads))),
            (Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.kv_heads))),
            (Use::InOut, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRoundsEight> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRoundsEight {
            rows: self.rows,
            chats: self.chats,
            tables: self.tables,
            heads: self.heads,
            kv_heads: self.kv_heads,
            slots: self.slots,
            pages: self.pages,
            eps: self.eps,
            scale: self.scale,
            starts: ground.address(self.starts)?,
            length: ground.address(self.length)?,
            whose: ground.address(self.whose)?,
            places: ground.address(self.places)?,
            table: ground.address(self.table)?,
            family: ground.address(self.family)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            q: ground.address(self.q)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.rounds_eight)(&raw, queue) }, of.why)
    }
}

/// Muse keep_all with full attention in Ink slabs of eight places
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeepEight {
    /// 1..=16384
    pub rows: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848
    pub slots: i32,
    pub eps: f32,
    /// read: i32 [rows], at a multiple of 4. the slot of each row; -1: it is not kept
    pub places: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub k: Spot,
    /// read: half [rows][kv_heads][128], at a multiple of 16
    pub v: Spot,
    /// read and written: u8 [slots][kv_heads][144], at a multiple of 16
    pub keys: Spot,
    /// read and written: u8 [slots][kv_heads][144], at a multiple of 16
    pub values: Spot,
}

#[repr(C)]
pub(crate) struct RawKeepEight {
    rows: i32,
    kv_heads: i32,
    slots: i32,
    eps: f32,
    places: u64,
    k: u64,
    v: u64,
    keys: u64,
    values: u64,
}
const _: () = assert!(size_of::<RawKeepEight>() == 56 && std::mem::offset_of!(RawKeepEight, values) == 48);

impl KeepEight {
    pub const NAME: &'static str = "attention_keep_eight";

    /// So many bytes `places` has; none if the numbers make no size.
    pub fn places_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(kv_heads), whole(144)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(kv_heads), whole(144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        self.places.takes("places", Self::places_bytes(self.rows), 4)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_heads), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "places", self.places.first(Self::places_bytes(self.rows))),
            (Use::In, "k", self.k.first(Self::k_bytes(self.rows, self.kv_heads))),
            (Use::In, "v", self.v.first(Self::v_bytes(self.rows, self.kv_heads))),
            (Use::InOut, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::InOut, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawKeepEight> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawKeepEight {
            rows: self.rows,
            kv_heads: self.kv_heads,
            slots: self.slots,
            eps: self.eps,
            places: ground.address(self.places)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.keep_eight)(&raw, queue) }, of.why)
    }
}

/// Muse prompt_all with full attention in Ink slabs of eight places
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptEight {
    /// 1..=16384
    pub rows: i32,
    /// 8..=32. of Q: 8 or 16 for each head of K and V
    pub heads: i32,
    /// 1..=2
    pub kv_heads: i32,
    /// 16..=67108848
    pub slots: i32,
    /// 1..=8388608
    pub pages: i32,
    /// 1..=134217728. rows that the chat has, as far as is known: only the time hangs on it
    pub expected: i32,
    pub eps: f32,
    pub scale: f32,
    /// read: i32 [1], at a multiple of 4. rows of the chat, those of this pass among them
    pub length: Spot,
    /// read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values
    pub table: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub q: Spot,
    /// read: half [rows][heads][128], at a multiple of 16
    pub gate: Spot,
    /// read: u8 [slots][kv_heads][144], at a multiple of 16
    pub keys: Spot,
    /// read: u8 [slots][kv_heads][144], at a multiple of 16
    pub values: Spot,
    /// work space: f32 [320][16640], at a multiple of 16. 21 MB, however many rows
    pub sums: Spot,
    /// written: half [rows][heads][128], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawPromptEight {
    rows: i32,
    heads: i32,
    kv_heads: i32,
    slots: i32,
    pages: i32,
    expected: i32,
    eps: f32,
    scale: f32,
    length: u64,
    table: u64,
    q: u64,
    gate: u64,
    keys: u64,
    values: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawPromptEight>() == 96 && std::mem::offset_of!(RawPromptEight, output) == 88);

impl PromptEight {
    pub const NAME: &'static str = "attention_prompt_eight";

    /// So many bytes `length` has; none if the numbers make no size.
    pub fn length_bytes() -> Option<u64> {
        bytes(32, &[whole(1)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(pages: i32) -> Option<u64> {
        bytes(32, &[whole(pages)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(kv_heads), whole(144)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(slots: i32, kv_heads: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(kv_heads), whole(144)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes() -> Option<u64> {
        bytes(32, &[whole(320), whole(16640)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("heads", &[self.heads], 8..=32)?;
        range("kv_heads", &[self.kv_heads], 1..=2)?;
        range("slots", &[self.slots], 16..=67108848)?;
        range("pages", &[self.pages], 1..=8388608)?;
        range("expected", &[self.expected], 1..=134217728)?;
        self.length.takes("length", Self::length_bytes(), 4)?;
        self.table.takes("table", Self::table_bytes(self.pages), 4)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.heads), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.heads), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.slots, self.kv_heads), 16)?;
        self.values.takes("values", Self::values_bytes(self.slots, self.kv_heads), 16)?;
        self.sums.takes("sums", Self::sums_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "length", self.length.first(Self::length_bytes())),
            (Use::In, "table", self.table.first(Self::table_bytes(self.pages))),
            (Use::In, "q", self.q.first(Self::q_bytes(self.rows, self.heads))),
            (Use::In, "gate", self.gate.first(Self::gate_bytes(self.rows, self.heads))),
            (Use::In, "keys", self.keys.first(Self::keys_bytes(self.slots, self.kv_heads))),
            (Use::In, "values", self.values.first(Self::values_bytes(self.slots, self.kv_heads))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPromptEight> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPromptEight {
            rows: self.rows,
            heads: self.heads,
            kv_heads: self.kv_heads,
            slots: self.slots,
            pages: self.pages,
            expected: self.expected,
            eps: self.eps,
            scale: self.scale,
            length: ground.address(self.length)?,
            table: ground.address(self.table)?,
            q: ground.address(self.q)?,
            gate: ground.address(self.gate)?,
            keys: ground.address(self.keys)?,
            values: ground.address(self.values)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Attention, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.prompt_eight)(&raw, queue) }, of.why)
    }
}
